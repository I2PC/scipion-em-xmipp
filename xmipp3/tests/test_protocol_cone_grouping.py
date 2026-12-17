import os
from collections import Counter
from contextlib import closing
from pathlib import Path
from shlex import split
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import mrcfile
import numpy as np
from pwem.objects import CTFModel, Particle, SetOfClasses2D, SetOfParticles, Transform
from pwem.protocols import EMProtocol
from pyworkflow.project import Manager
from pyworkflow.protocol import MODE_RESUME

from xmipp3.base import getXmippPath
from xmipp3.protocols.protocol_cone_grouping import GroupingModes, XmippProtConeGrouping

PROJECTION_MATRIX = np.array(
    [[0, 0, 1, 1.5], [0, 1, 0, -2.5], [-1, 0, 0, 3.5], [0, 0, 0, 1]]
)
CONE_MATRICES = {
    1: [[0, 1, 0, 2.5], [-1, 0, 0, -1.25], [0, 0, 1, 0], [0, 0, 0, 1]],
    3: [[0, 1, 0, -2], [1, 0, 0, 3], [0, 0, -1, 0], [0, 0, 0, 1]],
}
DEFOCUS = (15000.0, 13500.0, 23.0)
PHASE_SHIFT = 0.25


def _createParticles(root):
    stack = str(root / "original particles.mrcs")
    mrcfile.write(stack, np.zeros((2, 8, 8), dtype=np.float32))
    particles = SetOfParticles(filename=str(root / "input.sqlite"))
    particles.setSamplingRate(1.5)
    particles.setAlignmentProj()
    particles.setHasCTF(True)
    ctf = CTFModel()
    ctf.setStandardDefocus(*DEFOCUS)
    ctf.setResolution(4.0)
    ctf.setFitQuality(0.8)
    ctf.setPhaseShift(PHASE_SHIFT)
    for itemId, index in ((42, 2), (59, 1)):
        particle = Particle(objId=itemId, location=(index, stack))
        particle.setTransform(Transform(matrix=PROJECTION_MATRIX.copy()))
        particle.setCTF(ctf.clone())
        particles.append(particle)
    particles.write()
    return particles


class TestConeGrouping(TestCase):
    def setUp(self):
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.root = Path(tmpdir.name)
        self.particles = _createParticles(self.root)
        self.addCleanup(self.particles.close)

        self.grouping = self._prepareProtocol(
            XmippProtConeGrouping(groupingMode=GroupingModes.THRESHOLD.value)
        )
        source = EMProtocol()
        source._defineOutputs(outputParticles=self.particles)
        source.setObjId(1)
        self.grouping.inputParticles.set(source)
        self.grouping.inputParticles.setExtended("outputParticles")
        # Particle 42 belongs to two cones with distinct alignments. Cone 2 is empty.
        Path(self.grouping._getGroupingOutputStarPath()).write_text(
            "data_\n\nloop_\n_itemId\n_cone_group\n_angleRot\n_angleTilt\n"
            "_anglePsi\n_shiftX\n_shiftY\n_flip\n"
            "42 3 70 25 -90 -2.0 3.0 1\n"
            "42 1 70 25 90 2.5 -1.25 0\n"
            "59 1 70 25 90 2.5 -1.25 0\n"
        )
        Path(self.grouping._getGroupingReferenceMetadataPath()).write_text(
            "data_\n\nloop_\n_cone_group\n_n_particles\n1 2\n2 0\n3 1\n"
        )
        with patch.object(self.grouping, "_defineSourceRelation") as sourceRelation:
            self.grouping.createOutputStep(
                self.grouping.inputParticles.getUniqueId(),
                self.grouping._getGroupingArgs(),
            )
        self.sourceRelation = sourceRelation
        self.classes = self.grouping.outputClasses
        self.addCleanup(self.classes.close)

    def test_grouping_keeps_cone_alignments_and_links_source_particles(self):
        self.sourceRelation.assert_called_once_with(self.grouping.inputParticles, self.classes)
        self.assertEqual(
            [name for name, _ in self.grouping.iterOutputAttributes()], ["outputClasses"]
        )
        self.assertEqual(self.classes.getImages().getFileName(), self.particles.getFileName())

        classes = self._openSet(SetOfClasses2D, self.classes.getFileName())
        self.assertEqual(classes.getIdSet(), {1, 3})
        self.assertFalse(classes.hasRepresentatives())
        for coneId, expectedIds in ((1, {42, 59}), (3, {42})):
            with self.subTest(cone=coneId):
                cone = classes[coneId]
                self.assertEqual(cone.getIdSet(), expectedIds)
                self.assertFalse(cone.hasRepresentative())
                member = cone[42]
                self._assertConeAlignment(cone, member)
                self.assertEqual(member.getClassId(), coneId)
                self.assertEqual(member.getLocation(), self.particles[42].getLocation())
                self.assertEqual(member.getCTF().getDefocus(), DEFOCUS)
                self.assertAlmostEqual(member.getCTF().getPhaseShift(), PHASE_SHIFT)

    def test_class_creation_rejects_missing_particle_membership(self):
        groupedPath = Path(self.grouping._getGroupingOutputStarPath())
        groupedPath.write_text(
            "data_\n\nloop_\n_itemId\n_cone_group\n_anglePsi\n_shiftX\n_shiftY\n_flip\n"
            "42 1 90 2.5 -1.25 0\n"
        )

        inputParticlesId = self.grouping.inputParticles.getUniqueId()
        groupingArgs = self.grouping._getGroupingArgs()
        with patch.object(self.grouping, "_createSetOfClasses2D") as createClasses:
            with self.assertRaisesRegex(RuntimeError, "no membership for input itemId=59"):
                self.grouping.createOutputStep(inputParticlesId, groupingArgs)
        createClasses.assert_not_called()

    def test_grouping_requires_valid_mode_and_nonblank_symmetry(self):
        for mode in (None, 99):
            with self.subTest(mode=mode):
                self.grouping.groupingMode.set(mode)
                self.assertIn("Select a valid grouping mode.", self.grouping._validate())
        self.grouping.groupingMode.set(GroupingModes.NEAREST.value)

        for symmetry in (None, "   "):
            with self.subTest(symmetry=symmetry):
                self.grouping.symmetryGroup.set(symmetry)
                self.assertIn("Symmetry group is required.", self.grouping._validate())

    def test_blank_angular_threshold_is_valid_only_outside_threshold_mode(self):
        self.grouping.angularThresholdDeg.set(None)
        self.assertIn(
            "Angular threshold must be finite and between 0 and 90 degrees.",
            self.grouping._validate(),
        )
        for mode in (GroupingModes.NEAREST, GroupingModes.MIN_THRESHOLD):
            with self.subTest(mode=mode):
                self.grouping.groupingMode.set(mode.value)
                self.assertEqual(self.grouping._validate(), [])

    def test_mode_change_invalidates_grouping_and_class_creation(self):
        self.grouping._insertAllSteps()
        previousSteps = self.grouping.getSteps()
        for step in previousSteps:
            step.setFinished()

        with patch.object(self.grouping, "loadSteps", return_value=previousSteps):
            self.grouping._steps = []
            self.grouping._insertAllSteps()
            self.assertEqual(self.grouping._Protocol__updateDoneSteps(), 3)

            self.grouping.groupingMode.set(GroupingModes.MIN_THRESHOLD.value)
            self.grouping._steps = []
            self.grouping._insertAllSteps()
            self.assertEqual(self.grouping._Protocol__updateDoneSteps(), 1)
            self.assertEqual(
                [step.isFinished() for step in self.grouping.getSteps()],
                [True, False, False],
            )

    def test_grouping_rerun_replaces_both_star_files_at_their_original_paths(self):
        groupedPath = Path(self.grouping._getGroupingOutputStarPath())
        referencePath = Path(self.grouping._getGroupingReferenceMetadataPath())
        inputId = self.grouping.inputParticles.getUniqueId()
        groupingArgs = self.grouping._getGroupingArgs()

        def writeOutputs(program, args, **kwargs):
            tokens = split(args)
            self.assertEqual(Path(tokens[tokens.index("--out-star") + 1]), groupedPath)
            self.assertEqual(Path(tokens[tokens.index("--out-reference-md") + 1]), referencePath)
            with groupedPath.open("x") as grouped:
                grouped.write("New memberships")
            with referencePath.open("x") as references:
                references.write("New references")

        with (
            patch.object(self.grouping, "getCondaEnv", return_value={}),
            patch.object(self.grouping, "runJob", side_effect=writeOutputs),
        ):
            paths = self.grouping.groupIntoConesStep(inputId, groupingArgs)
        self.assertEqual(paths, (str(groupedPath), str(referencePath)))
        self.assertEqual(groupedPath.read_text(), "New memberships")
        self.assertEqual(referencePath.read_text(), "New references")

    def _prepareProtocol(self, protocol):
        protocol.setWorkingDir(str(self.root / type(protocol).__name__))
        protocol.makeWorkingDir()
        return protocol

    def _openSet(self, setType, filename):
        imageSet = setType(filename=filename)
        self.addCleanup(imageSet.close)
        imageSet.loadAllProperties()
        return imageSet

    def _assertConeAlignment(self, cone, member):
        self.assertTrue(cone.hasAlignment2D())
        np.testing.assert_allclose(
            member.getTransform().getMatrix(), CONE_MATRICES[cone.getObjId()], atol=1e-12
        )


class TestConeGroupingEndToEnd(TestCase):
    def test_grouping_and_continue_with_spaces_in_stack_filename(self):
        if not Path(getXmippPath("bin", "xmipp_cone_grouping")).is_file():
            self.skipTest("Requires xmipp_cone_grouping in the Xmipp installation")

        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        project = Manager(workspace=tmpdir.name).createProject("cone-grouping")
        self.addCleanup(project.closeMapper)
        os.chdir(project.path)

        particles = _createParticles(Path(tmpdir.name))
        self.addCleanup(particles.close)
        source = project.newProtocol(EMProtocol)
        project.saveProtocol(source)
        source._defineOutputs(outputParticles=particles)
        source.setFinished()
        source._store()

        protocol = project.newProtocol(
            XmippProtConeGrouping,
            numberOfGroups=3,
            groupingMode=GroupingModes.THRESHOLD.value,
            angularThresholdDeg=90,
        )
        protocol.inputParticles.set(source)
        protocol.inputParticles.setExtended("outputParticles")
        project.launchProtocol(protocol, wait=True)
        self.assertTrue(protocol.isFinished(), protocol.getError())

        memberships = Counter()
        with closing(protocol.outputClasses) as classes:
            for cone in classes:
                with closing(cone):
                    self.assertTrue(cone.hasAlignment2D())
                    for member in cone:
                        itemId = member.getObjId()
                        memberships[itemId] += 1
                        self.assertEqual(member.getLocation(), particles[itemId].getLocation())
                        self.assertEqual(member.getCTF().getDefocus(), DEFOCUS)
                        self.assertAlmostEqual(member.getCTF().getPhaseShift(), PHASE_SHIFT)
                        np.testing.assert_allclose(
                            member.getTransform().getMatrix()[2, [0, 1, 3]], 0, atol=1e-12
                        )
        self.assertEqual(set(memberships), particles.getIdSet())
        self.assertGreater(min(memberships.values()), 1)

        protocol.groupingMode.set(GroupingModes.NEAREST.value)
        protocol.runMode.set(MODE_RESUME)
        project.launchProtocol(protocol, wait=True)
        self.assertTrue(protocol.isFinished(), protocol.getError())

        memberships.clear()
        with closing(SetOfClasses2D(filename=protocol.outputClasses.getFileName())) as classes:
            for cone in classes:
                with closing(cone):
                    memberships.update(cone.getIdSet())
        self.assertEqual(memberships, Counter(particles.getIdSet()))

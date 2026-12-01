from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import mrcfile
import numpy as np
from pwem.objects import CTFModel, Particle, SetOfClasses2D, SetOfParticles, Transform

from pwem.protocols import EMProtocol

from xmipp3.protocols.protocol_cone_averaging import GroupingModes, XmippProtConeGrouping


PROJECTION_MATRIX = np.array(
    [[0, 0, 1, 1.5], [0, 1, 0, -2.5], [-1, 0, 0, 3.5], [0, 0, 0, 1]]
)
CONE_MATRICES = {
    1: [[0, 1, 0, 2.5], [-1, 0, 0, -1.25], [0, 0, 1, 0], [0, 0, 0, 1]],
    3: [[0, 1, 0, -2], [1, 0, 0, 3], [0, 0, -1, 0], [0, 0, 0, 1]],
}
DEFOCUS = (15000.0, 13500.0, 23.0)
PHASE_SHIFT = 0.25


class TestConeGrouping(TestCase):
    def setUp(self):
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.root = Path(tmpdir.name)
        self.particles = self._createParticles()

        self.grouping = self._prepareProtocol(
            XmippProtConeGrouping(groupingMode=GroupingModes.THRESHOLD.value)
        )
        source = EMProtocol()
        source._defineOutputs(outputParticles=self.particles)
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
            self.grouping.createOutputStep()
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

    def _createParticles(self):
        stack = str(self.root / "original.mrcs")
        mrcfile.write(stack, np.zeros((2, 8, 8), dtype=np.float32))
        particles = SetOfParticles(filename=str(self.root / "input.sqlite"))
        self.addCleanup(particles.close)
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

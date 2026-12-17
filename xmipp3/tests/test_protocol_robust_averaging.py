# ***************************************************************************
# * Authors:     Andres Contreras (andres.contreras@cnb.csic.es)
# *
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# ***************************************************************************/

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import mrcfile
import numpy as np
import pwem.emlib.metadata as md
from pwem.constants import ALIGN_2D, ALIGN_PROJ
from pwem.objects import (
    Class2D,
    CTFModel,
    Particle,
    SetOfClasses2D,
    SetOfParticles,
    Transform,
)
from pwem.protocols import EMProtocol
from pyworkflow.object import Pointer

from xmipp3.convert import rowToAlignment, writeSetOfParticles
from xmipp3.protocols.protocol_robust_averaging import XmippProtRobustAveraging

PROJECTION_MATRIX = np.array(
    [[0, 0, 1, 1.5], [0, 1, 0, -2.5], [-1, 0, 0, 3.5], [0, 0, 0, 1]]
)
CLASS_MATRICES = {
    1: [[0, 1, 0, 2.5], [-1, 0, 0, -1.25], [0, 0, 1, 0], [0, 0, 0, 1]],
    3: [[0, 1, 0, -2], [1, 0, 0, 3], [0, 0, -1, 0], [0, 0, 0, 1]],
}
DEFOCUS = (15000.0, 13500.0, 23.0)
PHASE_SHIFT = 0.25


class TestRobustAveraging(TestCase):
    def test_outputs_keep_original_particle_metadata_for_each_membership(self):
        with TemporaryDirectory() as tmpdir, ExitStack() as cleanup:
            root = Path(tmpdir)
            protocol = XmippProtRobustAveraging(gmmReweighting=False)
            protocol.setWorkingDir(str(root / "run"))
            protocol.makeWorkingDir()

            original_stack = root / "original.mrcs"
            mrcfile.write(original_stack, np.zeros((2, 8, 8), dtype=np.float32))
            location = (2, str(original_stack))
            matrix = np.array(
                [[0, -1, 0, 2.5], [1, 0, 0, -1.25], [0, 0, 1, 0], [0, 0, 0, 1]],
            )
            matrices = {2: matrix, 9: matrix.copy()}
            matrices[9][0, 3] = -2.0
            weights = {2: (0.8, 0.5), 9: (0.3, -0.75)}
            defocus = (15000.0, 13500.0, 23.0)
            phase_shift = 0.25
            particle = Particle(objId=42, location=location)
            ctf = CTFModel()
            ctf.setStandardDefocus(*defocus)
            ctf.setPhaseShift(phase_shift)
            particle.setCTF(ctf)

            particles = SetOfParticles(filename=str(root / "input_particles.sqlite"))
            cleanup.callback(particles.close)
            particles.setSamplingRate(1.5)
            particles.setHasCTF(True)
            particles.append(particle)
            particles.write()

            classes = SetOfClasses2D(filename=str(root / "input_classes.sqlite"))
            cleanup.callback(classes.close)
            source = EMProtocol()
            source._defineOutputs(outputParticles=particles)
            classes.setImages(Pointer(source, extended="outputParticles"))
            for class_id in (2, 5, 9):
                input_class = Class2D(objId=class_id)
                input_class.copyInfo(particles)
                input_class.setAlignment2D()
                classes.append(input_class)
                if class_id in matrices:
                    member = particle.clone()
                    member.setClassId(class_id)
                    member.setTransform(Transform(matrix=matrices[class_id].copy()))
                    input_class.append(member)
                    classes.update(input_class)
            classes.write()
            source._defineOutputs(outputClasses=classes)
            protocol.inputClasses.set(source)
            protocol.inputClasses.setExtended("outputClasses")

            # Model the metadata after CTF correction and applying the alignment.
            # It points to the temporary stack and has a zero residual transform.
            Path(protocol._getPreprocessedMetadataPath()).write_text(
                "data_\n\nloop_\n_itemId\n_ref\n_image\n_anglePsi\n_shiftX\n_shiftY\n"
                f"42 2 1@{protocol._getPreprocessedParticlesPath()} 0 0 0\n"
                f"42 9 2@{protocol._getPreprocessedParticlesPath()} 0 0 0\n"
            )
            Path(protocol._getOutputStarPath()).write_text(
                "data_\n\nloop_\n_itemId\n_ref\n_wRobust\n_wRobustStd\n"
                "42 9 0.3 -0.75\n42 2 0.8 0.5\n"
            )

            with patch.object(protocol, "_defineSourceRelation"):
                protocol.createOutputStep()

            for output_name, averages_path in (
                ("outputClasses_robust", protocol._getCorrectedAveragesPath()),
                ("outputClasses_standard", protocol._getOriginalAveragesPath()),
            ):
                with self.subTest(output=output_name):
                    output = getattr(protocol, output_name)
                    output.close()
                    reopened = SetOfClasses2D(filename=output.getFileName())
                    cleanup.callback(reopened.close)
                    reopened.loadAllProperties()
                    self.assertEqual(reopened.getIdSet(), {2, 9})
                    for stack_index, class_id in enumerate((2, 9), start=1):
                        with self.subTest(class_id=class_id):
                            output_class = reopened[class_id]
                            self.assertEqual(output_class.getSize(), 1)
                            self.assertEqual(output_class.getIdSet(), {42})
                            self.assertEqual(
                                output_class.getRepresentative().getLocation(),
                                (stack_index, averages_path),
                            )
                            result = output_class[42]
                            self.assertEqual(result.getClassId(), class_id)
                            self.assertEqual(result.getLocation(), location)
                            np.testing.assert_array_equal(
                                result.getTransform().getMatrix(), matrices[class_id]
                            )
                            result_ctf = result.getCTF()
                            self.assertEqual(result_ctf.getDefocus(), defocus)
                            self.assertEqual(result_ctf.getPhaseShift(), phase_shift)
                            robust, standardized = weights[class_id]
                            self.assertAlmostEqual(
                                result._xmippRobustWeight.get(), robust
                            )
                            self.assertAlmostEqual(
                                result._xmippRobustWeightStandardized.get(),
                                standardized,
                            )

            protocol.outputParticles.close()
            flat = SetOfParticles(filename=protocol.outputParticles.getFileName())
            cleanup.callback(flat.close)
            flat.loadAllProperties()
            self.assertEqual(flat.getAlignment(), ALIGN_2D)
            self.assertEqual(flat.getIdSet(), {42})
            winner = flat[42]
            self.assertEqual(winner.getClassId(), 2)
            self.assertEqual(winner.getLocation(), location)
            np.testing.assert_array_equal(winner.getTransform().getMatrix(), matrices[2])
            self.assertEqual(winner.getCTF().getDefocus(), defocus)
            self.assertEqual(winner.getCTF().getPhaseShift(), phase_shift)
            robust, standardized = weights[2]
            self.assertAlmostEqual(winner._xmippRobustWeight.get(), robust)
            self.assertAlmostEqual(winner._xmippRobustWeightStandardized.get(), standardized)


class TestRobustAveragingWithProjectionAlignment(TestCase):
    def setUp(self):
        tmpdir = TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.root = Path(tmpdir.name)
        self.particles = self._createParticles()
        self.source = EMProtocol()
        self.source._defineOutputs(outputParticles=self.particles)
        self.classes = self._createClasses()
        self.source._defineOutputs(outputClasses=self.classes)

    def _createClasses(self):
        classes = SetOfClasses2D(filename=str(self.root / "input_classes.sqlite"))
        self.addCleanup(classes.close)
        classes.setImages(Pointer(self.source, extended="outputParticles"))
        for classId, itemIds in ((1, (42, 59)), (3, (42,))):
            inputClass = Class2D(objId=classId)
            inputClass.copyInfo(self.particles)
            inputClass.setAlignment2D()
            inputClass.setRepresentative(None)
            classes.append(inputClass)
            for itemId in itemIds:
                member = self.particles[itemId].clone()
                member.setClassId(classId)
                member.setTransform(Transform(matrix=np.array(CLASS_MATRICES[classId], dtype=float)))
                inputClass.append(member)
            classes.update(inputClass)
        classes.write()
        return classes

    def test_high_weight_subset_keeps_projection_alignment_for_reconstruction(self):
        averaging = self._prepareAveraging()
        # Class 3 wins on GMM weight even though class 1 has the higher raw weight.
        Path(averaging._getOutputStarPath()).write_text(
            "data_\n\nloop_\n_itemId\n_ref\n_wRobust\n_wRobustStd\n_wRobustGmm\n"
            "42 1 0.8 0.75 0.3\n42 3 0.6 0.5 0.9\n59 1 0.5 -0.75 0.2\n"
        )
        with patch.object(averaging, "_defineSourceRelation"):
            averaging.createOutputStep()

        for classes in (averaging.outputClasses_robust, averaging.outputClasses_standard):
            self.addCleanup(classes.close)
            outputClass = classes[3]
            self.assertTrue(outputClass.hasAlignment2D())
            np.testing.assert_allclose(
                outputClass[42].getTransform().getMatrix(), CLASS_MATRICES[3], atol=1e-12
            )

        averaging.outputParticles.close()
        weighted = self._openSet(SetOfParticles, averaging.outputParticles.getFileName())
        self.assertTrue(weighted.hasAlignmentProj())
        self.assertEqual(weighted.getIdSet(), {42, 59})
        winner = weighted[42]
        self.assertEqual(winner.getClassId(), 3)
        self.assertEqual(winner.getLocation(), self.particles[42].getLocation())
        self.assertEqual(winner.getCTF().getDefocus(), DEFOCUS)
        self.assertAlmostEqual(winner._xmippRobustWeight.get(), 0.6)
        self.assertAlmostEqual(winner._xmippRobustWeightStandardized.get(), 0.5)
        self.assertAlmostEqual(winner._xmippRobustWeightGmm.get(), 0.9)
        np.testing.assert_array_equal(winner.getTransform().getMatrix(), PROJECTION_MATRIX)

        subset = SetOfParticles(filename=str(self.root / "high_weights.sqlite"))
        self.addCleanup(subset.close)
        subset.copyInfo(weighted)
        subset.copyItems(
            weighted, itemSelectedCallback=lambda p: p._xmippRobustWeightGmm.get() > 0.5
        )
        reconstructionInput = str(self.root / "reconstruction.xmd")
        writeSetOfParticles(subset, reconstructionInput)

        metadata = md.MetaData(reconstructionInput)
        self.assertEqual(metadata.size(), 1)
        row = md.getFirstRow(metadata)
        self.assertEqual(row.getValue(md.MDL_ITEM_ID), 42)
        np.testing.assert_allclose(
            rowToAlignment(row, ALIGN_PROJ).getMatrix(), PROJECTION_MATRIX, atol=1e-12
        )

    def test_gmm_weights_in_scientific_notation_are_compared_numerically(self):
        averaging = self._prepareAveraging()
        Path(averaging._getOutputStarPath()).write_text(
            "data_\n\nloop_\n_itemId\n_ref\n_wRobust\n_wRobustStd\n_wRobustGmm\n"
            "42 1 0.8 0.75 2e-05\n42 3 0.6 0.5 0.1\n59 1 0.5 -0.75 0.2\n"
        )
        with patch.object(averaging, "_defineSourceRelation"):
            averaging.createOutputStep()

        for _, output in averaging.iterOutputAttributes():
            self.addCleanup(output.close)
        winner = averaging.outputParticles[42]
        self.assertEqual(winner.getClassId(), 3)
        self.assertAlmostEqual(winner._xmippRobustWeightGmm.get(), 0.1)

    def test_ctf_correction_reuses_images_and_preserves_membership_alignment(self):
        averaging = self._prepareAveraging()
        averaging.convertInputStep()
        memberships = md.MetaData(averaging._getInputParticlesPath())
        first = md.getFirstRow(memberships).clone()
        first.setValue(md.MDL_REF, 5)
        first.setValue(md.MDL_CTF_DEFOCUSU, first.getValue(md.MDL_CTF_DEFOCUSU) + 100)
        first.addToMd(memberships)

        def correctCtf(inputMetadataPath, outputParticlesPath, outputMetadataPath):
            uniqueImages = md.MetaData(inputMetadataPath)
            self.assertEqual(uniqueImages.size(), 3)
            corrected = md.MetaData()
            rows = [row.clone() for row in md.iterRows(uniqueImages)]
            for row in reversed(rows):
                row.removeLabel(md.MDL_CTF_DEFOCUSU)
                correctionId = row.getValue(md.MDL_ITEM_ID)
                row.setValue(md.MDL_IMAGE, f"{correctionId}@{outputParticlesPath}")
                row.addToMd(corrected)
            corrected.write(outputMetadataPath)

        with patch.object(averaging, "_correctCtf", side_effect=correctCtf) as correct:
            alignmentInputs = md.MetaData(averaging._correctMembershipCtf(memberships))
        correct.assert_called_once()

        for label in (md.MDL_ITEM_ID, md.MDL_REF, md.MDL_ANGLE_PSI,
                      md.MDL_SHIFT_X, md.MDL_SHIFT_Y, md.MDL_FLIP):
            self.assertEqual(alignmentInputs.getColumnValues(label), memberships.getColumnValues(label))
        self.assertFalse(alignmentInputs.containsLabel(md.MDL_CTF_DEFOCUSU))
        self.assertEqual(
            [location.split("@")[0] for location in alignmentInputs.getColumnValues(md.MDL_IMAGE)],
            ["1", "2", "1", "3"],
        )

    def test_invalid_images_are_reported_and_kept_with_zero_weight(self):
        averaging = self._prepareAveraging()
        stack = self.particles[42].getFileName()
        images = np.zeros((2, 8, 8), dtype=np.float32)
        images[0, 0, 0] = np.nan
        mrcfile.write(stack, images, overwrite=True)
        averaging.convertInputStep()
        averaging.correctCtf.set(False)

        def applyAlignment(inputMetadataPath, outputParticlesPath, outputMetadataPath):
            rows = md.MetaData(inputMetadataPath)
            self.assertEqual(rows.getColumnValues(md.MDL_ITEM_ID), [42, 42])
            aligned = np.zeros((2, 8, 8), dtype=np.float32)
            aligned[0, 0, 0] = -1e20
            mrcfile.write(outputParticlesPath, aligned)
            for rowId in rows:
                index = 1 if rows.getValue(md.MDL_REF, rowId) == 1 else 2
                rows.setValue(md.MDL_IMAGE, f"{index}@{outputParticlesPath}", rowId)
            rows.write(outputMetadataPath)

        # A class-specific invalid value can also arise after alignment.
        with patch.object(averaging, "_applyAlignment", side_effect=applyAlignment):
            averaging.preprocessStep()
        valid = md.MetaData(averaging._getPreprocessedMetadataPath())
        self.assertEqual(valid.getColumnValues(md.MDL_REF), [3])
        Path(averaging._getOutputStarPath()).write_text(
            "data_\n\nloop_\n_itemId\n_ref\n_wRobust\n_wRobustStd\n_wRobustGmm\n"
            "42 3 -0.5 0 0\n"
        )
        with patch.object(averaging, "_defineSourceRelation"), patch.object(
            averaging, "warning"
        ) as warning:
            averaging.createOutputStep()
        self.assertIn("Excluded 2 particle image(s)", warning.call_args.args[0])
        self.assertIn("Classes: 1 (2)", warning.call_args.args[0])
        report = {
            (row.getValue(md.MDL_ITEM_ID), row.getValue(md.MDL_REF)): row.getValue(md.MDL_COMMENT)
            for row in md.iterRows(averaging._getExtraPath("excluded_images.xmd"))
        }
        self.assertEqual(report, {(42, 1): "contains extreme value", (59, 1): "contains NaN"})

        for classes in (averaging.outputClasses_robust, averaging.outputClasses_standard):
            self.addCleanup(classes.close)
            self.assertTrue(classes[1]._xmippAllImagesExcluded.get())
            self.assertFalse(classes[3]._xmippAllImagesExcluded.get())
            with mrcfile.open(classes[1].getRepresentative().getFileName()) as blank:
                np.testing.assert_array_equal(blank.data, 0)
            self.assertEqual(classes[3].getRepresentative().getIndex(), 1)
            self.assertExcluded(classes[1][42], "contains extreme value")
            self.assertExcluded(classes[1][59], "contains NaN")
        weighted = averaging.outputParticles
        self.addCleanup(weighted.close)
        self.assertExcluded(weighted[59], "contains NaN")
        self.assertFalse(weighted[42]._xmippExcluded.get())
        self.assertEqual(weighted[42].getClassId(), 3)

    def test_all_invalid_images_skip_preprocessing_and_estimation(self):
        averaging = self._prepareAveraging()
        stack = self.particles[42].getFileName()
        mrcfile.write(stack, np.full((2, 8, 8), -1e20, dtype=np.float32), overwrite=True)
        averaging.convertInputStep()

        with patch.object(averaging, "runJob") as runJob:
            averaging.preprocessStep()
            averaging.averageEstimationStep()
        runJob.assert_not_called()
        with patch.object(averaging, "_defineSourceRelation"), patch.object(averaging, "warning"):
            averaging.createOutputStep()

        for _, output in averaging.iterOutputAttributes():
            self.addCleanup(output.close)
        for particle in averaging.outputParticles:
            self.assertExcluded(particle, "contains extreme value")
        self.assertEqual(averaging.outputParticles.getIdSet(), {42, 59})

    def assertExcluded(self, particle, reason):
        self.assertTrue(particle._xmippExcluded.get())
        self.assertEqual(particle._xmippExclusionReason.get(), reason)
        self.assertEqual(particle._xmippRobustWeight.get(), 0)
        self.assertEqual(particle._xmippRobustWeightStandardized.get(), 0)
        self.assertEqual(particle._xmippRobustWeightGmm.get(), 0)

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

    def _prepareAveraging(self):
        averaging = XmippProtRobustAveraging()
        averaging.setWorkingDir(str(self.root / "averaging"))
        averaging.makeWorkingDir()
        averaging.inputClasses.set(self.source)
        averaging.inputClasses.setExtended("outputClasses")
        return averaging

    def _openSet(self, setType, filename):
        imageSet = setType(filename=filename)
        self.addCleanup(imageSet.close)
        imageSet.loadAllProperties()
        return imageSet

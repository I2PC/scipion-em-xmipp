# ******************************************************************************
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# ******************************************************************************

from collections import defaultdict
import json
import math
from pathlib import Path
from shlex import quote

import mrcfile
import numpy as np
import pwem.emlib.metadata as md
from pwem.emlib.image import ImageHandler
from pwem.objects import Particle
from pwem.protocols import ProtClassify2D
from pyworkflow.constants import BETA
from pyworkflow.protocol.params import BooleanParam, FloatParam, GT, LE, PointerParam
from pyworkflow.utils.path import cleanPath, makePath

from xmipp3.base import XmippProtocol
from xmipp3.convert import writeSetOfParticles, xmippToLocation
from .protocol_average_estimation_gmm import (
    GMM_WEIGHT_COL,
    ROBUST_WEIGHT_COL,
    WEIGHT_COLUMN_TO_ATTRIBUTE,
)


class XmippProtConeSubsetAveraging(ProtClassify2D, XmippProtocol):
    """Select and average the highest- and lowest-weight particles in each cone."""

    _label = "cone subset averaging"
    _conda_env = "xmipp_pyTorch"
    _devStatus = BETA

    def _defineParams(self, form):
        form.addSection(label="Input")
        form.addParam(
            "inputConeAveraging",
            PointerParam,
            pointerClass="XmippProtConeAveraging",
            label="Cone averaging protocol",
            help="Completed cone averaging run containing the weighted output particles.",
        )
        form.addParam(
            "selectionPercentage",
            FloatParam,
            default=10.0,
            validators=[GT(0), LE(100)],
            label="Percentage of particles (%)",
            help="Percentage of highest and lowest final weights to select per cone, "
            "rounded up to a whole particle.",
        )
        form.addParam(
            "correctCtf",
            BooleanParam,
            default=True,
            label="Correct CTF before averaging?",
            help="Apply Wiener CTF correction in the original image coordinates before "
            "aligning the selected particles to their cones. Disable for already corrected images.",
        )
        form.addParallelSection(threads=0, mpi=4)

    def _insertAllSteps(self):
        self._insertFunctionStep("selectParticlesStep")
        self._insertFunctionStep("prepareParticlesStep")
        self._insertFunctionStep("averageSubsetsStep")
        self._insertFunctionStep("createOutputStep")

    def _getParticles(self):
        return self.inputConeAveraging.get().outputParticles

    def _selectionPath(self):
        return self._getExtraPath("selectedParticles.json")

    def _readSelection(self):
        with open(self._selectionPath()) as selectionFile:
            return json.load(selectionFile)

    def _averagesPath(self, name):
        return self._getExtraPath(f"{name}ConeAverages.mrcs")

    def _validate(self):
        parent = self.inputConeAveraging.get()
        if parent is None or not hasattr(parent, "outputParticles"):
            return ["Select a cone averaging protocol with weighted output particles."]
        particles = parent.outputParticles
        if not particles.hasAlignmentProj():
            return ["The cone averaging output must contain projection alignments."]
        if self.correctCtf.get() and not particles.hasCTF():
            return ["CTF correction requires CTF metadata on the input particles."]
        return []

    def selectParticlesStep(self):
        parent = self.inputConeAveraging.get()
        particles = self._getParticles()
        weightColumn = GMM_WEIGHT_COL if parent.gmmReweighting.get() else ROBUST_WEIGHT_COL
        weightAttribute = WEIGHT_COLUMN_TO_ATTRIBUTE[weightColumn]
        byCone = defaultdict(list)
        for particle in particles:
            itemId = particle.getObjId()
            cone = particle.getClassId()
            weight = particle.getAttributeValue(weightAttribute)
            if cone is None or weight is None or not math.isfinite(weight):
                raise ValueError(f"Particle {itemId} has no valid cone or final weight.")
            byCone[cone].append((weight, itemId))

        percentage = self.selectionPercentage.get()
        if not 0 < percentage <= 100:
            raise ValueError("Selection percentage must be greater than 0 and at most 100.")
        selection = {"best": {}, "worst": {}}
        for cone, weightedIds in sorted(byCone.items()):
            orderedIds = [itemId for _, itemId in sorted(weightedIds)]
            count = math.ceil(len(orderedIds) * percentage / 100)
            selection["best"][str(cone)] = orderedIds[-count:]
            selection["worst"][str(cone)] = orderedIds[:count]
        if not byCone:
            raise ValueError("The cone averaging output contains no particles.")
        with open(self._selectionPath(), "w") as selectionFile:
            json.dump(selection, selectionFile)

        writeSetOfParticles(particles, self._getTmpPath("inputParticles.xmd"))

    def prepareParticlesStep(self):
        parent = self.inputConeAveraging.get()
        groupedPath = self._getTmpPath("groupedParticles.star")
        args = (
            f"--input-xmd {quote(self._getTmpPath('inputParticles.xmd'))} "
            f"--out-star {quote(groupedPath)} --out-group-column ref "
            f"--n-groups {parent.numberOfGroups.get()} "
            f"--grouping-batch-size {parent.groupingBatchSize.get()} "
            f"--symmetry-group {quote(parent.symmetryGroup.get())} "
        )
        if parent.deduplicateReferences.get():
            args += "--deduplicate-references "
        self.runJob("xmipp_cone_grouping", args, env=self.getCondaEnv(), numberOfMpi=1)

        selection = self._readSelection()
        selectedCones = {
            itemId: int(cone)
            for subset in selection.values()
            for cone, ids in subset.items()
            for itemId in ids
        }
        selectedMd = md.MetaData()
        for row in md.iterRows(md.MetaData(groupedPath)):
            itemId = row.getValue(md.MDL_ITEM_ID)
            if itemId in selectedCones:
                if row.getValue(md.MDL_REF) != selectedCones[itemId]:
                    raise RuntimeError(f"Recomputed cone does not match the saved cone for particle {itemId}.")
                row.addToMd(selectedMd)
        if selectedMd.size() != len(selectedCones):
            raise RuntimeError("Some selected particles are missing from the grouped metadata.")
        selectedMd.write(self._getTmpPath("selectedParticles.xmd"))

    def _prepareConeParticles(self, geometryInput, workDir):
        """Correct and align only the selected particles of the current cone."""
        particles = self._getParticles()
        if self.correctCtf.get():
            correctedStack = str(workDir / "ctfCorrectedParticles.mrcs")
            correctedMd = str(workDir / "ctfCorrectedParticles.xmd")
            args = (
                f"-i {quote(geometryInput)} -o {quote(correctedStack)} "
                f"--save_metadata_stack {quote(correctedMd)} --keep_input_columns "
                f"--sampling_rate {particles.getSamplingRate()} "
            )
            if particles.isPhaseFlipped():
                args += "--phase_flipped "
            self.runJob("xmipp_ctf_correct_wiener2d", args, numberOfMpi=self.numberOfMpi.get())
            geometryInput = correctedMd

        preparedStack = str(workDir / "preparedParticles.mrcs")
        preparedMd = str(workDir / "preparedParticles.xmd")
        args = (
            f"-i {quote(geometryInput)} -o {quote(preparedStack)} "
            f"--save_metadata_stack {quote(preparedMd)} "
            "--keep_input_columns --apply_transform"
        )
        self.runJob("xmipp_transform_geometry", args, numberOfMpi=self.numberOfMpi.get())
        return preparedMd

    def averageSubsetsStep(self):
        selection = self._readSelection()
        selectedMd = md.MetaData(self._getTmpPath("selectedParticles.xmd"))
        rowsByCone = defaultdict(list)
        for row in md.iterRows(selectedMd):
            rowsByCone[row.getValue(md.MDL_REF)].append(row.getObjId())

        handler = ImageHandler()
        averages = {name: [] for name in selection}
        workDir = Path(self._getTmpPath("conePreparation"))
        # Clear any intermediate files left by an interrupted averaging step.
        cleanPath(str(workDir))
        for cone in sorted(selection["best"], key=int):
            makePath(str(workDir))
            try:
                coneMd = md.MetaData()
                row = md.Row()
                for objId in rowsByCone[int(cone)]:
                    row.readFromMd(selectedMd, objId)
                    row.addToMd(coneMd)
                geometryInput = str(workDir / "selectedParticles.xmd")
                coneMd.write(geometryInput)
                preparedMd = self._prepareConeParticles(geometryInput, workDir)
                locations = {
                    row.getValue(md.MDL_ITEM_ID): xmippToLocation(row.getValue(md.MDL_IMAGE))
                    for row in md.iterRows(md.MetaData(preparedMd))
                }

                for name, cones in selection.items():
                    ids = cones[cone]
                    first = handler.read(locations[ids[0]]).getData()
                    total = np.array(first, dtype=np.float64)
                    for itemId in ids[1:]:
                        total += handler.read(locations[itemId]).getData()
                    averages[name].append((total / len(ids)).astype(np.float32))
            finally:
                cleanPath(str(workDir))

        for name, images in averages.items():
            with mrcfile.new(self._averagesPath(name), overwrite=True) as stack:
                stack.set_data(np.stack(images))
                stack.set_image_stack()
                stack.voxel_size = self._getParticles().getSamplingRate()

    def createOutputStep(self):
        particles = self._getParticles()
        selection = self._readSelection()
        for name, cones in selection.items():
            selected = self._createSetOfParticles(suffix=f"_{name}")
            selected.copyInfo(particles)
            ids = {itemId for coneIds in cones.values() for itemId in coneIds}
            for particle in particles:
                if particle.getObjId() in ids:
                    selected.append(particle.clone())

            averages = self._createSetOfAverages(suffix=f"_{name}")
            averages.setSamplingRate(particles.getSamplingRate())
            for index, cone in enumerate(sorted(cones, key=int), start=1):
                average = Particle()
                average.setObjId(int(cone))
                average.setClassId(int(cone))
                average.setLocation(index, self._averagesPath(name))
                averages.append(average)

            self._defineOutputs(**{f"outputParticles_{name}": selected, f"outputAverages_{name}": averages})
            self._defineSourceRelation(particles, selected)
            self._defineSourceRelation(selected, averages)

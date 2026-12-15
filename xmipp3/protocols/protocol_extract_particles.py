# **************************************************************************
# *
# * Authors:     J.M. De la Rosa Trevin (jmdelarosa@cnb.csic.es)
# *              Laura del Cano (ldelcano@cnb.csic.es)
# *              Adrian Quintana (aquintana@cnb.csic.es)
# *              Javier Vargas (jvargas@cnb.csic.es)
# *              Grigory Sharov (sharov@igbmc.fr)
# *
# * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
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
# *
# **************************************************************************

import json
from os.path import exists

import pwem.emlib.metadata as md
import pyworkflow.utils as pwutils
from pyworkflow.object import Integer, Set, String
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.constants import STEPS_PARALLEL, LEVEL_ADVANCED, STATUS_FINISHED
import pyworkflow.protocol.params as params
from pwem.protocols import ProtExtractParticles
from pwem.objects import Particle

from xmipp3.base import XmippProtocol
from xmipp3.convert import (micrographToCTFParam, writeMicCoordinates,
                            xmippToLocation, setXmippAttributes)
from xmipp3.constants import OTHER
from xmipp3.protocols.protocol_streaming_base import XmippStreamingBase
from pyworkflow import BETA, UPDATED, NEW, PROD

FACTOR_BOXSIZE = 1.5
BULK_COORD_LOAD_MIN_MICS = 100

class XmippProtExtractParticles(XmippStreamingBase, ProtStreamingBase, ProtExtractParticles, XmippProtocol):
    """Extracts particle images from micrographs based on provided coordinates.
    This essential step prepares particle stacks for further processing such as
    classification and reconstruction.

    AI Generated:

    ## Overview

    The Extract Particles protocol cuts out particle images from micrographs
    using a set of input coordinates. This is one of the central steps in a
    cryo-EM workflow, because it transforms the coordinate list produced by
    picking into an actual stack of particle images that can later be
    classified, aligned, and reconstructed.

    In practical use, extraction is much more than simple cropping. The
    protocol can also rescale the particles, remove extreme pixel outliers,
    invert contrast, apply phase flipping, normalize the images, and annotate
    each particle with local quality descriptors. These operations make the
    extracted particles more suitable for downstream analysis and can strongly
    influence the quality of 2D classes and later 3D reconstructions.

    For a biological user, the main idea is that this protocol defines exactly
    what the “working particle images” will look like in the rest of the
    project. Choices made here affect both interpretability and the behavior of
    later algorithms.

    ## Inputs and General Workflow

    The protocol starts from a **set of coordinates**, and from the micrographs
    associated with those coordinates. In some workflows, the extraction can
    also be performed from a different set of micrographs, provided that the
    relationship between the coordinates and the micrographs is still valid.

    For each micrograph, the protocol reads the coordinate positions,
    optionally rescales them if the extraction micrographs differ from the
    picking micrographs, and cuts particle boxes centered at those positions.
    Before or during extraction, the protocol may apply several preprocessing
    operations to the micrograph or to the particle images, such as dust
    removal, downsampling, phase flipping, contrast inversion, and
    normalization.

    The final output is a **set of particles** ready for downstream processing.

    ## Choosing the Particle Box Size

    The **particle box size** is one of the most important parameters. It
    defines how large the extracted particle image will be, in pixels.

    Biologically and practically, the box should be large enough to contain the
    full particle plus a surrounding region of background. The background is
    important because many downstream methods use it to estimate noise
    statistics and to stabilize alignment. If the box is too small, part of the
    particle may be cut off, which can strongly damage classification and
    refinement. If it is too large, unnecessary background is added, increasing
    computational cost and sometimes making alignment harder.

    The protocol suggests a box size close to **1.5 times the picking box size**,
    which is often a good starting point. In routine workflows, users should
    visually inspect a few extracted particles to verify that the particle fits
    comfortably within the box without wasting too much empty area.

    ## Rescaling and Downsampling

    The protocol can optionally **rescale particles during extraction**. This
    can be done by specifying a downsampling factor, a target output box size,
    or a target sampling rate.

    This option is especially useful in early stages of processing. Larger
    particles at very fine sampling may be unnecessarily expensive for initial
    2D classification, whereas a moderate downsampling often speeds up
    processing considerably without compromising early decisions.

    When particles are rescaled, the protocol also adjusts the coordinate
    scaling and the extraction box size accordingly. An advanced option allows
    the user to **force the output particle box size**, which can be useful in
    specialized workflows but should be used carefully because it may break the
    original size ratio between picking and extraction.

    From a biological point of view, rescaling does not change the underlying
    specimen, but it changes how finely the image is sampled. A strong
    downsampling can remove high-resolution information, so it is usually
    appropriate for exploratory or initial classification steps rather than for
    the final high-resolution stages.

    ## Border Handling

    By default, Xmipp skips particles whose boxes would extend outside the
    micrograph borders. This is often a sensible behavior because border
    particles are incomplete and may be problematic in downstream analysis.

    However, the protocol allows the user to **fill pixels outside the borders**
    with the nearest available pixel values. This makes it possible to retain
    particles near the edges of the micrograph.

    In practice, this option is only useful if those edge particles are expected
    to be important. In most workflows, excluding border particles is safer,
    since partially boxed particles often behave poorly in classification.

    ## Dust Removal

    The protocol can perform **dust removal**, which replaces extreme pixel
    outliers with values drawn from a more normal image background distribution.

    This step is recommended in many cryo-EM workflows because micrographs may
    contain very bright or very dark artifacts caused by detector defects,
    contaminants, or occasional image anomalies. Such pixels can interfere with
    normalization and classification.

    The **dust threshold** controls how extreme a pixel must be before it is
    replaced. For cryo-EM data, moderate thresholds are usually appropriate.
    For negative stain or other higher-contrast images, users may need to be
    more conservative, since the true signal itself may become extreme.

    Biologically, dust removal is not meant to alter the particle signal. Its
    purpose is to eliminate obvious non-biological artifacts.

    ## Contrast Inversion

    The protocol can **invert image contrast** during extraction. This is often
    necessary because different software packages expect particles with
    opposite contrast conventions.

    In most standard cryo-EM workflows using Xmipp, Relion, Spider, or EMAN
    conventions, particles are usually expected to be
    **white on a dark background**. If the raw micrographs show particles as
    dark features on a bright background, inversion is recommended.

    This step does not change the structure, only the sign convention of the
    image. Nevertheless, it is important because using the wrong contrast
    convention can confuse downstream methods or make visual inspection
    misleading.

    ## Phase Flipping

    The protocol can apply **CTF phase flipping** during extraction, provided
    that CTF information is available for the micrographs.

    Phase flipping compensates for the phase reversals introduced by the
    contrast transfer function. This is a relatively simple form of CTF
    correction and is useful in some processing traditions, particularly in
    Xmipp and EMAN workflows.

    However, not all packages expect or require phase-flipped particles. Some
    modern refinement programs prefer to work with unflipped particles and
    model the CTF internally. Therefore, this option should be chosen according
    to the overall workflow.

    From a biological perspective, phase flipping can improve the coherence of
    particle images, but only if the CTF estimation is reliable. It should not
    be used unless valid CTF information is attached to the micrographs.

    ## Normalization

    The protocol can **normalize the extracted particles**, which is strongly
    recommended in most workflows. Normalization places the particle images on
    a more consistent intensity scale and typically forces the background to
    have approximately zero mean and unit variance.

    Several normalization strategies are available. The simplest normalizes the
    whole image. More refined methods estimate the background from pixels
    outside a given circular radius and normalize with respect to that
    background. The **Ramp** option also subtracts a background trend before
    normalization.

    The **background radius** determines which pixels are considered background.
    If set automatically, the protocol uses approximately half the box size.
    This works well in many cases, but users should ensure that the chosen
    background region is mostly outside the particle.

    Normalization is extremely important biologically and computationally
    because it makes particles more comparable across micrographs and imaging
    conditions.

    ## Patch Size and Local Micrograph Quality Measures

    An additional feature of this protocol is that it computes local descriptors
    of the micrograph region around each coordinate, including measures related
    to **local variance** and **Gini coefficient**. These can help characterize
    whether a particle lies in a noisy or heterogeneous local region of the
    micrograph.

    The **patch size** controls the neighborhood used for this local analysis.
    If not set manually, the protocol uses a value related to the particle box
    size.

    These descriptors do not directly alter the particles, but they are useful
    for later quality analysis or filtering. In practice, they provide extra
    information about whether a coordinate came from a locally stable or
    problematic region of the micrograph.

    ## Coordinate Scaling and Different Micrograph Sources

    If extraction is performed from a micrograph set different from the one
    used for picking, the protocol automatically handles the difference in
    sampling rate and rescales the coordinates accordingly.

    This is important in workflows where picking was done on one representation
    of the micrographs and extraction is performed on another. The protocol is
    designed to preserve geometric consistency, but users should still make
    sure that the coordinate-to-micrograph relationship is correct.

    From a practical point of view, this feature is very useful in multiscale
    workflows, where picking may happen on downsampled micrographs and
    extraction on full-resolution ones.


    ## Outputs and Their Interpretation

    The protocol produces a **set of extracted particles**. Each particle
    retains its coordinate and micrograph association, and when available it
    may also carry CTF information and local quality descriptors.

    These particles are the main working dataset for downstream cryo-EM
    analysis. Their appearance, sampling, normalization state, and possible
    phase flipping all depend on the choices made in this protocol.

    Biologically, the output should be understood as the standardized image
    representation of the experimental particle projections that will be used
    for all later computational interpretation.

    ## Practical Recommendations

    A good general strategy is to begin with a reasonable box size that
    comfortably contains the particle plus background, and to keep normalization
    enabled. Dust removal is also usually beneficial.

    If the dataset is large or the particle is big, moderate rescaling can
    greatly accelerate initial classification. For final high-resolution work,
    however, it is often preferable to return to particles extracted at the
    most appropriate sampling.

    Contrast inversion should be chosen according to the requirements of the
    downstream software. Phase flipping should only be used when it is
    consistent with the rest of the workflow and when reliable CTF estimates
    are available.

    Users should also inspect a representative subset of extracted particles
    visually. This remains one of the best ways to verify that the box size,
    normalization, and contrast choices are sensible.

    ## Final Perspective

    The Extract Particles protocol is one of the key points where raw cryo-EM
    data become a workable particle dataset. It does not just crop boxes: it
    defines the image representation that downstream algorithms will receive.

    For most cryo-EM users, careful configuration of this protocol is essential.
    Good extraction choices can make the rest of the workflow easier, cleaner,
    and more robust, while poor choices can propagate problems throughout
    classification and reconstruction.
    """
    _label = 'extract particles'
    _devStatus = UPDATED
    RESIZE_FACTOR = 0
    RESIZE_DIMENSIONS = 1
    RESIZE_SAMPLINGRATE = 2
    
    def __init__(self, **kwargs):
        ProtExtractParticles.__init__(self, **kwargs)
        self.stepsExecutionMode = STEPS_PARALLEL

    #--------------------------- DEFINE param functions ------------------------
    def _definePreprocessParams(self, form):
        form.addParam('boxSize', params.IntParam,
                      label='Particle box size (px)', allowsPointers=True, default=-1,
                      # validators=[params.Positive],
                      help='This is the size of the boxed particles (in pixels). '
                           'Note that if the downsample option is used, the particles will be boxed using a '
                           'downsampled box size that maintains the ratio with the original extraction box size.'
                           'Use the wizard to select a box size automatically. '
                           'This is calculated by multiplying 1.5 * box size used for picking.')

        form.addParam('doResize', params.BooleanParam, default=False,
                      label='Rescale particles?',
                      help='If you set to *Yes*, you should provide a resize option.')

        form.addParam('resizeOption', params.EnumParam,
                      choices=['Factor', 'Dimensions', 'Sampling Rate'],
                      condition='doResize',
                      default=self.RESIZE_FACTOR,
                      label="Resize option", display=params.EnumParam.DISPLAY_COMBO,
                      help='Select an option to resize the images: \n '
                           '_Factor_: Set a resize factor to resize. \n '
                           '_Dimensions_: Set the output dimensions in pixels. \n'
                           '_Sampling Rate_: Set the desire sampling rate to resize.')

        # downFactor should always be 1.0 or greater
        geOne = params.GE(1.0, error='Value should be greater or equal than 1.0')

        form.addParam('downFactor', params.FloatParam, default=1.0,
                      validators=[geOne],
                      label='Downsampling factor',
                      condition='doResize and resizeOption==%d' % self.RESIZE_FACTOR,
                      help='Select a value greater than 1.0 to reduce the size '
                           'of micrographs before extracting the particles. '
                           'If 1.0 is used, no downsample is applied. '
                           'Non-integer downsample factors are possible. ')

        form.addParam('resizeDim', params.IntParam, default=0,
                      condition='doResize and resizeOption==%d' % self.RESIZE_DIMENSIONS,
                      allowsPointers=True,
                      label='Re-scaled size (px)',
                      help='Size in pixels of the particle images <x> <y=x> <z=x>.')

        form.addParam('resizeSamplingRate', params.FloatParam, default=1.0,
                      condition='doResize and resizeOption==%d' % self.RESIZE_SAMPLINGRATE,
                      allowsPointers=True,
                      label='Resize sampling rate (Å/px)',
                      help='Set the new output sampling rate.')

        form.addParam('boxSizeForced', params.IntParam,
                      label='Force output particle box size (px)', default=-1,
                      condition='doResize and resizeOption!=%d' % self.RESIZE_DIMENSIONS,
                      expertLevel=LEVEL_ADVANCED,
                      help='By default, this is set to -1, meaning that if the downsample option is used, the particles '
                           'will be boxed using a downsampled box size that maintains the ratio with the '
                           'original extraction box size. If a value is specified (forced), the output extraction '
                           'box size will be applied directly to the downsampled micrographs, '
                           'losing the original size ratio.')

        form.addParam('doBorders', params.BooleanParam, default=False,
                      label='Fill pixels outside borders',
                      help='Xmipp by default skips particles whose boxes fall '
                           'outside of the micrograph borders. Set this '
                           'option to True if you want those pixels outside '
                           'the borders to be filled with the closest pixel '
                           'value available')
        
        form.addSection(label='Preprocess')

        form.addParam('doRemoveDust', params.BooleanParam, default=True,
                      label='Dust removal (Recommended)', important=True,
                      help='Sets pixels with unusually large values to random '
                           'values from a Gaussian with zero-mean and '
                           'unity-standard deviation.')

        form.addParam('thresholdDust', params.FloatParam, default=5,
                      condition='doRemoveDust', expertLevel=LEVEL_ADVANCED,
                      label='Threshold for dust removal',
                      help='Pixels with a signal higher or lower than this '
                           'value times the standard deviation of the image '
                           'will be affected. For cryo, 3.5 is a good value. '
                           'For high-contrast negative stain, the signal '
                           'itself may be affected so that a higher value may '
                           'be preferable.')

        form.addParam('doInvert', params.BooleanParam, default=True,
                      label='Invert contrast', 
                      help='Invert the contrast if your particles are black '
                           'over a white background.  Xmipp, Spider, Relion '
                           'and Eman require white particles over a black '
                           'background. Frealign (up to v9.07) requires black '
                           'particles over a white background')
        
        form.addParam('doFlip', params.BooleanParam, default=False,
                      label='Phase flipping',
                      help='Use the information from the CTF to compensate for '
                           'phase reversals.\n'
                           'Phase flip is recommended in Xmipp or Eman\n'
                           '(even Wiener filtering and bandpass filter are '
                           'recommended for obtaining better 2D classes)\n'
                           'Otherwise (Frealign, Relion, Spider, ...), '
                           'phase flip is not recommended.')

        form.addParam('doNormalize', params.BooleanParam, default=True,
                      label='Normalize (Recommended)', 
                      help='It subtract a ramp in the gray values and '
                           'normalizes so that in the background there is 0 '
                           'mean and standard deviation 1.')
        form.addParam('normType', params.EnumParam,
                      choices=['OldXmipp','NewXmipp','Ramp'], default=2,
                      condition='doNormalize', expertLevel=LEVEL_ADVANCED,
                      display=params.EnumParam.DISPLAY_COMBO,
                      label='Normalization type', 
                      help='OldXmipp (mean(Image)=0, stddev(Image)=1). \n'
                           'NewXmipp (mean(background)=0, '
                           'stddev(background)=1) \n  '
                           'Ramp (subtract background+NewXmipp).')
        form.addParam('backRadius', params.IntParam, default=-1,
                      condition='doNormalize',
                      label='Background radius (px)', expertLevel=LEVEL_ADVANCED,
                      help='Pixels outside this circle are assumed to be noise '
                           'and their stddev is set to 1. Radius for '
                           'background circle definition (in pix.). If this '
                           'value is less than or equal to 0, then half the box size is used.')
        
        form.addParam('patchSize', params.IntParam, default=-1, 
                      label='Patch size for the variance filter (px)', 
                      expertLevel=LEVEL_ADVANCED,
                      help='Windows size to make the variance filter and '
                           'compute the Gini coeff. A twice of the particle '
                           'size is recommended. Set at -1 applies 1.5*BoxSize.')

        form.addParam('doEvalVar', params.BooleanParam, default=False,
                      label='Evaluate variance',
                      help='Evaluate the variance around the particle. It '
                           'helps identifying bad particles later through '
                           'some characterization of the particle environment '
                           '(it adds the ScoreGini and ScoreVar variables).')

        form.addParallelSection(threads=4, mpi=1)
        self._defineStreamingParams(form)

    #--------------------------- INSERT steps functions ------------------------
    def _prepareStreamingGenerator(self):
        # Reproduces ProtExtractParticles._insertAllSteps' own
        # initialization (pwem, shared across every extraction protocol)
        # now that ProtStreamingBase._insertAllSteps replaces it with a
        # single resumableStepGeneratorStep.
        self.micDict = {}
        self.coordDict = {}
        self.initialIds = self._insertInitialSteps()

        # Watermark-based discovery state (replaces pwem's _loadInputList,
        # which reconstructs a fresh Set from inputSet.getFileName() and
        # does a full Python-side scan every poll). A mic/CTF/other-mic
        # discovered via the watermark but not yet folded into
        # self.micDict (because the batch isn't full and the stream
        # isn't closed) stays pending and is retried every poll until it
        # is actually scheduled.
        self._micsWatermark = 0
        self._pendingMicIds = set()
        self._otherMicsWatermark = 0
        self._pendingOtherMicIds = set()
        self._otherIdByCoordId = {}
        self._ctfWatermark = 0
        self._pendingCtfIds = set()
        self._ctfIdByCoordId = {}
        # The micrographs each of those inputs has (by name), to know once
        # they are closed which picked micrographs can be extracted at all
        self._ctfMicNames = set()
        self._otherMicNames = set()
        self._leftOutReported = False

    def stepsGeneratorStep(self) -> None:
        self._prepareStreamingGenerator()
        self.newDeps = []

        while not getattr(self, 'finished', False):
            # A failed step makes the executor stop and then join every
            # thread, this generator included: keep polling and the
            # run hangs for good with nothing left to do.
            if self._streamingMustStop():
                break

            self._checkNewInput()
            self._checkNewOutput()

            if getattr(self, 'finished', False):
                break

            self._streamingSleepOnWait()

        self._insertFunctionStep(self.createOutputStep,
                                 prerequisites=self.newDeps, needsGPU=False)

    def _insertInitialSteps(self):
        # Just overwrite this function to load some info
        # before the actual processing
        self._setupBasicProperties()

        return []

    def _getExtractArgs(self):
        """ Should be implemented in sub-classes to define the argument
        list that should be passed to the picking step function.
        """
        return [self.doInvert.get(),
                self._getNormalizeArgs(),
                self.doBorders.get()]

    def _insertNewMicsSteps(self, inputMics):
        """ Own step hook (not pwem's extractMicrographStep/
        extractMicrographListStep) so completion tracking comes from the
        persisted step graph instead of pwem's os.path.exists(micDoneFn)
        marker file. """
        return self._insertNewMics(inputMics,
                                   lambda mic: mic.getMicName(),
                                   self._insertExtractMicrographStepOwn,
                                   self._insertExtractMicrographListStepOwn,
                                   *self._getExtractArgs())

    def _insertExtractMicrographStepOwn(self, mic, prerequisites, *args):
        return self._insertFunctionStep('extractMicrographStepOwn',
                                        mic.getMicName(), *args,
                                        prerequisites=prerequisites)

    def _insertExtractMicrographListStepOwn(self, micList, prerequisites, *args):
        return self._insertFunctionStep('extractMicrographListStepOwn',
                                        [mic.getMicName() for mic in micList],
                                        *args, prerequisites=prerequisites)

    def extractMicrographStepOwn(self, micKey, *args):
        mic = self.micDict[micKey]
        coordList = self.coordDict[mic.getObjId()]
        self._convertCoordinates(mic, coordList)
        self.info("Extracting micrograph: %s " % mic.getFileName())
        # One micrograph failing must not fail the step and with it the
        # whole run: it is left out, and Continue extracts it again.
        self._extractMicrographList([mic], *args)

    def extractMicrographListStepOwn(self, micKeyList, *args):
        micList = []
        for micName in micKeyList:
            mic = self.micDict[micName]
            coordList = self.coordDict[mic.getObjId()]
            self._convertCoordinates(mic, coordList)
            self.info("Extracting micrograph: %s " % mic.getFileName())
            micList.append(mic)

        self._extractMicrographList(micList, *args)

    def _getFinishedProcessedMicKeys(self):
        """ Mic keys whose own extraction step has actually FINISHED, read
        from the persisted step graph - replaces the old
        os.path.exists(micDoneFn) marker-file check as the durable source
        of truth for "has this mic's extraction run". """
        finishedKeys = set()
        # Only this run's steps: every micrograph not yet published gets a
        # new one, and an earlier, finished step of one that failed would
        # have it read - and failed again - before its new one has run.
        for step in getattr(self, '_steps', []) or []:
            funcName = getattr(step, 'funcName', None)
            if hasattr(funcName, 'get'):
                funcName = funcName.get()
            if funcName not in ('extractMicrographStepOwn',
                                'extractMicrographListStepOwn'):
                continue
            if not step.isFinished():
                continue

            argsStr = getattr(step, 'argsStr', None)
            if hasattr(argsStr, 'get'):
                argsStr = argsStr.get('[]')
            try:
                args = json.loads(argsStr or '[]')
            except (TypeError, ValueError):
                continue
            if not args:
                continue

            if funcName == 'extractMicrographListStepOwn':
                if isinstance(args[0], list):
                    finishedKeys.update(args[0])
            else:
                finishedKeys.add(args[0])

        return finishedKeys

    def _checkNewInput(self):
        newMics = self._loadInputList()
        outputMicIds = self._getOutputMicIds()

        # Published by an earlier run: known, but not extracted again.
        for micKey in [micKey for micKey, mic in newMics.items()
                       if mic.getObjId() in outputMicIds]:
            self.micDict[micKey] = newMics.pop(micKey)

        if newMics:
            fDeps = self._insertNewMicsSteps(newMics.values())
            self.newDeps.extend(fDeps)
            self.updateSteps()

        # Only ids pwem's own batching actually folded into self.micDict
        # this round are truly scheduled - anything else discovered stays
        # pending and gets retried next poll (see _loadInputList).
        scheduledIds = {mic.getObjId() for mic in self.micDict.values()}
        self._pendingMicIds.difference_update(scheduledIds)
        if self._micsOther():
            consumedOtherIds = {
                self._otherIdByCoordId.pop(coordId)
                for coordId in scheduledIds
                if coordId in self._otherIdByCoordId
            }
            self._pendingOtherMicIds.difference_update(consumedOtherIds)
        if self._useCTF():
            consumedCtfIds = {
                self._ctfIdByCoordId.pop(coordId)
                for coordId in scheduledIds
                if coordId in self._ctfIdByCoordId
            }
            self._pendingCtfIds.difference_update(consumedCtfIds)

    def _getOutputMicIds(self):
        if not hasattr(self, '_outputMicIds'):
            outputParts = getattr(self, 'outputParticles', None)
            self._outputMicIds = set() if outputParts is None or outputParts.getSize() == 0 else {int(micId) for micId in outputParts.getUniqueValues('_micId')}
        return self._outputMicIds

    def _shouldBulkLoadCoords(self, micDict):
        micCount = len(micDict)
        totalMicCount = self.getCoords().getMicrographs().getSize()
        return micCount >= BULK_COORD_LOAD_MIN_MICS and totalMicCount > 0 and micCount * 2 >= totalMicCount

    def _loadCoordsForMics(self, coordSet, micDict):
        micList = {}

        if self._shouldBulkLoadCoords(micDict):
            micById = {mic.getObjId(): (micKey, mic) for micKey, mic in micDict.items()}
            coordsByMic = {}
            for coord in coordSet.iterItems():
                micId = coord.getMicId()
                if micId in micById:
                    coordsByMic.setdefault(micId, []).append(coord.clone())

            for micId, coordList in coordsByMic.items():
                micKey, mic = micById[micId]
                self.coordDict[micId] = coordList
                micList[micKey] = mic
        else:
            for micKey, mic in micDict.items():
                micId = mic.getObjId()
                coordList = [coord.clone() for coord in coordSet.iterItems(where='_micId=%s' % micId)]
                if coordList:
                    self.coordDict[micId] = coordList
                    micList[micKey] = mic

        return micList

    def _loadInputCoords(self, micDict):
        # Load via the logical input's own Pointer instead of
        # reconstructing a fresh SetOfCoordinates from a raw storage
        # filename, which ties discovery to how the Set is persisted.
        coordSet = self.inputCoordinates.get()
        if not hasattr(coordSet, '_xmippMd'):
            # Mirrors pwem's own defensive patch for this xmipp-specific
            # attribute, needed before loadAllProperties() on some
            # SetOfCoordinates instances.
            coordSet._xmippMd = String()
        coordSet.loadAllProperties()
        try:
            micList = self._loadCoordsForMics(coordSet, micDict)
            self.coordsClosed = coordSet.isStreamClosed()
        finally:
            coordSet.close()
        return micList

    def _loadInputList(self):
        """ Backend-agnostic replacement for ProtExtractParticles._loadInputList
        (pwem): discovers only mics/CTFs/other-mics above their logical id
        watermark instead of reconstructing a fresh Set from a filename
        and scanning it whole. """
        coordMicsPointer = self.getCoords().getMicrographs(asPointer=True)
        coordMicsSet = self._loadLogicalSet(coordMicsPointer)
        try:
            newIds, self._micsWatermark = self._discoverIdsAfter(coordMicsSet, self._micsWatermark)
            producerClosed = coordMicsSet.isStreamClosed()
            knownMicIds = {mic.getObjId() for mic in self.micDict.values()}
            knownMicIds.update(self._pendingMicIds)
            if producerClosed:
                newIds, terminalConsistent = self._reconcileClosedStreamIds(
                    coordMicsSet, newIds, knownMicIds, True, watermarkAttr='_micsWatermark')
            else:
                terminalConsistent = True
            self._pendingMicIds.update(newIds)
            candidateMics = self._loadLogicalSetItemsByIds(coordMicsSet, self._pendingMicIds)
            candidateMics = [XmippStreamingBase._hydrateLogicalSetItemAcquisition(coordMicsSet, mic) for mic in candidateMics]
            micDict = {mic.getMicName(): mic for mic in candidateMics}
            self.micsClosed = producerClosed and terminalConsistent
        finally:
            coordMicsSet.close()

        if self._micsOther():
            otherMicsSet = self._loadLogicalSet(self.inputMicrographs)
            try:
                newOtherIds, self._otherMicsWatermark = self._discoverIdsAfter(
                    otherMicsSet, self._otherMicsWatermark,
                )
                self._pendingOtherMicIds.update(newOtherIds)
                candidateOtherMics = self._loadLogicalSetItemsByIds(
                    otherMicsSet, self._pendingOtherMicIds,
                )
                oMicDict = {mic.getMicName(): mic for mic in candidateOtherMics}
                self.__dict__.setdefault('_otherMicNames', set()).update(oMicDict)
                otherClosed = otherMicsSet.isStreamClosed()
            finally:
                otherMicsSet.close()
            self.micsClosed = self.micsClosed and otherClosed

            micDictNew = {}
            for micKey, mic in micDict.items():
                if micKey in oMicDict:
                    oMic = oMicDict[micKey]
                    # Track the other-set id this match consumed before
                    # copyObjId() overwrites it, so _checkNewInput can
                    # prune it from _pendingOtherMicIds once (and only
                    # once) the coord side actually gets scheduled.
                    self._otherIdByCoordId[mic.getObjId()] = oMic.getObjId()
                    oMic.copyObjId(mic)
                    micDictNew[micKey] = oMic
            micDict = micDictNew

        if self._useCTF():
            ctfSet = self._loadLogicalSet(self.ctfRelations)
            try:
                newCtfIds, self._ctfWatermark = self._discoverIdsAfter(
                    ctfSet, self._ctfWatermark,
                )
                self._pendingCtfIds.update(newCtfIds)
                candidateCtfs = self._loadLogicalSetItemsByIds(
                    ctfSet, self._pendingCtfIds,
                )
                ctfDict = {
                    ctf.getMicrograph().getMicName(): ctf
                    for ctf in candidateCtfs
                }
                self.__dict__.setdefault('_ctfMicNames', set()).update(ctfDict)
                ctfClosed = ctfSet.isStreamClosed()
            finally:
                ctfSet.close()

            micDictNew = {}
            for micKey, mic in micDict.items():
                if micKey in ctfDict:
                    ctf = ctfDict[micKey]
                    self._ctfIdByCoordId[mic.getObjId()] = ctf.getObjId()
                    mic.setCTF(ctf)
                    micDictNew[micKey] = mic
            micDict = micDictNew
            self.ctfsClosed = ctfClosed
        else:
            self.ctfsClosed = True

        micDict = self._loadInputCoords(micDict)

        return micDict

    def _fillAmplitudeContrast(self, mic):
        """ Some micrograph sets lose the amplitude contrast of their acquisition: it would reach the CTF file of the
        phase flip as None and the extraction of that micrograph would fail. Take it from the micrograph its CTF was
        estimated on, or else from the micrographs of the CTF set. """
        acquisition = mic.getAcquisition()
        if acquisition is None or acquisition.getAmplitudeContrast() is not None:
            return
        ctf = mic.getCTF()
        sources = [getattr(ctf, 'getMicrograph', lambda: None)()]
        ctfMics = self.ctfRelations.get().getMicrographs() if self.ctfRelations.hasValue() else None
        if ctfMics is not None:
            sources += [ctfMics, ctfMics.getFirstItem()]
        for source in sources:
            sourceAcquisition = source.getAcquisition() if source is not None else None
            value = sourceAcquisition.getAmplitudeContrast() if sourceAcquisition is not None else None
            if value is not None:
                acquisition.setAmplitudeContrast(value)
                return

    def _areAllMicsProcessed(self):
        """
        This condition determines if the processing is complete when all the
        micrographs associated with the input coordinates that can be
        extracted have been processed. Called once every input is closed: a
        picked micrograph without a CTF (e.g. its estimation failed, or a
        consensus left it out), or without its micrograph to extract from,
        never comes, and waiting for it would keep the run going for ever.
        """
        coordSet = self._loadLogicalSet(self.inputCoordinates)
        try:
            pickedMics = set(coordSet.getUniqueValues("_micName"))
        finally:
            coordSet.close()

        extractable = set(pickedMics)
        if self._useCTF():
            extractable &= getattr(self, '_ctfMicNames', set())
        if self._micsOther():
            extractable &= getattr(self, '_otherMicNames', set())
        self._reportLeftOut(pickedMics - extractable)

        return extractable.issubset(self.micDict)

    def _reportLeftOut(self, leftOut):
        """ Says once in the log which picked micrographs are not extracted,
        and why. """
        if not leftOut or getattr(self, '_leftOutReported', False):
            return
        self._leftOutReported = True
        reasons = []
        if self._useCTF():
            reasons.append("CTF")
        if self._micsOther():
            reasons.append("micrograph to extract from")
        names = sorted(leftOut)
        shown = ", ".join(names[:20]) + (" and %d more" % (len(names) - 20) if len(names) > 20 else "")
        self.info("%d micrograph(s) have coordinates but no %s: they are left out: %s"
                  % (len(names), " nor ".join(reasons) or "input", shown))

    def _checkNewOutput(self):
        if getattr(self, 'finished', False):
            return

        outputMicIds = self._getOutputMicIds()
        finishedMicKeys = self._getFinishedProcessedMicKeys()
        processedMics = [
            mic for micKey, mic in self.micDict.items()
            if mic.getObjId() in outputMicIds or micKey in finishedMicKeys
        ]
        inputLen = len(self.micDict)
        streamClosed = self._isStreamClosed()
        allKnownProcessed = len(processedMics) == inputLen
        allMicsProcessed = self._areAllMicsProcessed() if streamClosed and allKnownProcessed else False
        self.finished = streamClosed and allKnownProcessed and allMicsProcessed
        streamMode = Set.STREAM_CLOSED if self.finished else Set.STREAM_OPEN

        newOutput = [mic for mic in processedMics if mic.getObjId() not in outputMicIds]

        if newOutput:
            self._updateOutputPartSet(newOutput, streamMode)
            # Read once: a failed one is not published, and would
            # otherwise be read, and fail, again on every poll.
            outputMicIds.update(mic.getObjId() for mic in newOutput)
            self.__dict__.setdefault('_handledExtractMicIds', set()).update(
                mic.getObjId() for mic in newOutput)
        elif self.finished:
            self._updateOutputPartSet([], Set.STREAM_CLOSED)
        else:
            return

        if self.finished:
            self._failIfEveryExtractionFailed(
                getattr(self, '_handledExtractMicIds', set()))

    #--------------------------- STEPS functions -------------------------------
    def _extractMicrographList(self, micList, *args):
        """ Extract particles one micrograph at a time, isolating a
        corrupted/failing micrograph so it does not crash the whole
        batch (and hence the whole protocol).
        """
        for mic in micList:
            try:
                self._extractMicrograph(mic, *args)
            except Exception as e:
                self.error(
                    "Micrograph %s failed during particle extraction "
                    "(%s); skipping it." % (mic.getMicName(), e)
                )

    def _extractMicrograph(self, mic, doInvert, normalizeArgs, doBorders):
        """ Extract particles from one micrograph """
        fnLast = mic.getFileName()
        baseMicName = pwutils.removeBaseExt(fnLast)
        outputRoot = str(self._getExtraPath(baseMicName))
        fnPosFile = self._getMicPos(mic)
        boxSize = self._getExtractBoxSize()
        downFactor = self._getDownFactor()
        patchSize = self.patchSize.get() if self.patchSize.get() > 0 \
                    else int(boxSize*1.5*downFactor)

        particlesMd = 'particles@%s' % fnPosFile
        # Every temporary file this micrograph creates, so cleanup can
        # name them instead of globbing a prefix.
        micTmpFiles = []

        # If it has coordinates extract the particles
        if exists(fnPosFile):
            # Create a list with micrographs operations (programs in xmipp) and
            # the required command line parameters (except input/ouput files)
            micOps = []

            if self.doEvalVar:
                try:
                    # Compute the variance and Gini coeff. of the part. and mic., resp.
                    args  =  '--pos %s' % fnPosFile
                    args += ' --mic %s' % fnLast
                    args += ' --patchSize %d' % patchSize
                    self.runJob('xmipp_coordinates_noisy_zones_filter', args)
                except:
                    print("'xmipp_coordinates_noisy_zones_filter' have failed for "
                          "%s micrograph. We continue..." % mic.getMicName())

            def getMicTmp(suffix):
                fn = self._getTmpPath(baseMicName + suffix)
                micTmpFiles.append(fn)
                return fn

            # Check if it is required to downsample our micrographs
            if self.notOne(downFactor):
                fnDownsampled = getMicTmp("_downsampled.xmp")
                args = "-i %s -o %s --step %f --method fourier"
                self.runJob('xmipp_transform_downsample',
                            args % (fnLast, fnDownsampled, downFactor))
                fnLast = fnDownsampled

            if self.doRemoveDust:
                fnNoDust = getMicTmp("_noDust.xmp")
                args = " -i %s -o %s --bad_pixels outliers %f"
                self.runJob('xmipp_transform_filter',
                            args % (fnLast, fnNoDust, self.thresholdDust))
                fnLast = fnNoDust

            if self._useCTF():
                # We need to write a Xmipp ctfparam file
                # to perform the phase flip on the micrograph
                fnCTF = self._getTmpPath("%s.ctfParam" % baseMicName)
                micTmpFiles.append(fnCTF)
                self._fillAmplitudeContrast(mic)
                micrographToCTFParam(mic, fnCTF)
                # Insert step to flip micrograph
                if self.doFlip:
                    fnFlipped = getMicTmp('_flipped.xmp')
                    args = " -i %s -o %s --ctf %s --sampling %f"
                    self.runJob('xmipp_ctf_phase_flip',
                                args % (fnLast, fnFlipped, fnCTF,
                                        self._getNewSampling()))
                    fnLast = fnFlipped
            else:
                fnCTF = None

            args = " -i %s --pos %s" % (fnLast, particlesMd)
            args += " -o %s.mrcs --Xdim %d" % (outputRoot, boxSize)

            if doInvert:
                args += " --invert"

            if fnCTF:
                args += " --ctfparam " + fnCTF
            
            if doBorders:
                args += " --fillBorders"

            self.runJob("xmipp_micrograph_scissor", args)

            # Normalize
            if normalizeArgs:
                self.runJob('xmipp_transform_normalize',
                            '-i %s.mrcs %s' % (outputRoot, normalizeArgs))
        else:
            raise RuntimeError("Converted coordinates are missing for micrograph %s: %s" % (mic.getMicName(), fnPosFile))

        # Clean exactly the temporary files this micrograph created. The
        # old pattern was a prefix glob, so finishing "mic1" also deleted
        # "mic10"'s working files while that micrograph was still being
        # extracted in a parallel step.
        if not pwutils.envVarOn("SCIPION_DEBUG_NOCLEAN"):
            for fn in micTmpFiles:
                pwutils.cleanPath(fn)

    def _getNormalizeArgs(self):
        if not self.doNormalize:
            return ''

        normType = self.getEnumText("normType")
        args = "--method %s " % normType

        if normType != "OldXmipp":
            bgRadius = self.backRadius.get()
            if bgRadius <= 0:
                bgRadius = int(self._getExtractBoxSize() / 2)
            args += " --background circle %d" % bgRadius

        return args

    #--------------------------- INFO functions --------------------------------
    def _validate(self):
        errors = []
        if self.doResize:
            downFactor = self._getDownFactor()
            if downFactor < 1:
                errors.append('The new particles size should be smaller than the current one')

        if self.boxSize.get() == -1:
            self.boxSize.set(self.getBoxSize())

        if self.boxSize <= 0:
            errors.append('Box size must be positive.')
        else:
            self.boxSize.set(self.getEven(self.boxSize))

        if self.doNormalize:
            if self.backRadius >= int(self.boxSize.get() / 2):
                errors.append("Background radius for normalization should be "
                              "equal or less than half of the box size.")

        # doFlip can only be selected if CTF information
        # is available on picked micrographs
        if self.doFlip and not self._useCTF():
            errors.append('Phase flipping cannot be performed unless '
                          'CTF information is provided.')

        # We cannot check this if the protocol is in streaming.

        #self._setupCtfProperties() # setup self.micKey among others
        # if self._useCTF() and self.micKey is None:
        #     errors.append('Some problem occurs matching micrographs and CTF.\n'
        #                   'There were micrographs for which CTF was not found '
        #                   'either using micName or micId.\n')

        # Clear the CTFs if micrograph source is "same as picking" to avoid unconsistencies
        if not self._micsOther():
            self.inputMicrographs.set(None)

        errors.extend(self._validateParallelProcessing())
        return errors

    def _validateParallelProcessing(self):
        # pyworkflow's executor always reserves one thread out of
        # numberOfThreads for its own bookkeeping, and one more of the
        # remaining slots is permanently held by the streaming generator
        # step for the whole run - at least 3 threads are needed to leave
        # a worker slot free for extraction.
        if self.numberOfThreads.get() < 3:
            return ['Please assign at least 3 threads: one is reserved by '
                    'the executor for its own bookkeeping and another is '
                    'permanently held by the streaming generator.']
        return []

    def _citations(self):
        return ['Vargas2013b']
    
    def _summary(self):
        summary = []
        summary.append("Micrographs source: %s"
                       % self.getEnumText("downsampleType"))
        summary.append("Particle box size: %d" % self.boxSize)
        
        if not hasattr(self, 'outputParticles'):

            summary.append("Output images not ready yet.") 
        else:
            summary.append("Particles extracted: %d" %
                           self.outputParticles.getSize())
        
        return summary
    
    def _methods(self):
        methodsMsgs = []

        if self.getStatus() == STATUS_FINISHED:
            msg = ("A total of %d particles of size %d were extracted"
                   % (self.getOutput().getSize(), self.boxSize))
            
            if self._micsOther():
                msg += (" from another set of micrographs: %s"
                        % self.getObjectTag('inputMicrographs'))
            
            msg += " using coordinates %s" % self.getObjectTag('inputCoordinates')
            msg += self.methodsVar.get('')
            methodsMsgs.append(msg)

            if self.doRemoveDust:
                methodsMsgs.append("Removed dust over a threshold of %s."
                                   % self.thresholdDust)
            if self.doInvert:
                methodsMsgs.append("Inverted contrast on images.")
            if self._doDownsample():
                methodsMsgs.append("Particles downsampled by a factor of %0.2f."
                                   % self._getDownFactor())
            if self.doNormalize:
                methodsMsgs.append("Normalization: %s."
                                   % self.getEnumText('normType'))

        return methodsMsgs

    # --------------------------- UTILS functions ------------------------------
    def _convertCoordinates(self, mic, coordList):
        writeMicCoordinates(mic, coordList, self._getMicPos(mic),
                            getPosFunc=self._getPos)
    
    def _micsOther(self):
        """ Return True if other micrographs are used for extract. """
        return self.downsampleType == OTHER

    def _isStreamClosed(self):
        # All required streaming inputs must be closed before flushing the
        # final partial batch. ctfsClosed is True when CTF is not used.
        return self.coordsClosed and self.micsClosed and self.ctfsClosed

    def _useCTF(self):
        return self.ctfRelations.hasValue()

    def _doDownsample(self):
        return self._getDownFactor() > 1.0

    def notOne(self, value):
        return abs(value - 1) > 0.0001

    def _getNewSampling(self):
        newSampling = self.samplingMics

        if self._doDownsample():
            # Set new sampling, it should be the input sampling of the used
            # micrographs multiplied by the downFactor
            newSampling *= self._getDownFactor()

        return newSampling

    def _getDownFactor(self):
        downFactor = 1
        if self.doResize:
            if self.resizeOption == self.RESIZE_FACTOR:
                downFactor = self.downFactor.get()
            elif self.resizeOption == self.RESIZE_SAMPLINGRATE:
                downFactor = self.resizeSamplingRate.get()/self.getCoordSampling()
            elif self.resizeOption == self.RESIZE_DIMENSIONS:
                downFactor = self.boxSize.get()/self.resizeDim.get()

        return float(downFactor)

    def _getExtractBoxSize(self):
        if self.boxSize.get() == -1:
            boxSize = int(self.getBoxSize())
        else:
            boxSize = int(self.boxSize.get())

        downFactor =  self._getDownFactor()
        if downFactor > 1:
            newBoxSize = self.getEven(boxSize/downFactor)
        else:
            newBoxSize = boxSize

        if self.boxSizeForced.get() != -1: # Force output box size
            newBoxSize = self.boxSizeForced.get()

        return int(newBoxSize)

    def _setupBasicProperties(self):
        # Set sampling rate (before and after doDownsample) and inputMics
        # according to micsSource type
        inputCoords = self.getCoords()
        mics = inputCoords.getMicrographs()
        self.samplingInput = inputCoords.getMicrographs().getSamplingRate()
        self.samplingMics = self.getInputMicrographs().getSamplingRate()
        self.samplingFactor = float(self.samplingMics / self.samplingInput)

        scale = self.getBoxScale()
        self.debug("Scale: %f" % scale)
        if self.notOne(scale):
            # If we need to scale the box, then we need to scale the coordinates
            getPos = lambda coord: (int(coord.getX() * scale),
                                    int(coord.getY() * scale))
        else:
            getPos = lambda coord: coord.getPosition()
        # Store the function to be used for scaling coordinates
        self._getPos = getPos

    def getInputMicrographs(self):
        """ Return the micrographs associated to the SetOfCoordinates or
        Other micrographs. """
        if not self._micsOther():
            return self.inputCoordinates.get().getMicrographs()
        else:
            return self.inputMicrographs.get()

    def _storeMethodsInfo(self, fnImages):
        """ Store some information when the protocol finishes. """
        mdImgs = md.MetaData(fnImages)
        total = mdImgs.size()
        mdImgs.removeDisabled()
        zScoreMax = mdImgs.getValue(md.MDL_ZSCORE, mdImgs.lastObject())
        numEnabled = mdImgs.size()
        numRejected = total - numEnabled
        msg = ""

        if self.doFlip:
            msg += "\nPhase flipping was performed."

        self.methodsVar.set(msg)

    def getCoords(self):
        return self.inputCoordinates.get()

    def getOutput(self):
        if (self.hasAttribute('outputParticles') and
            self.outputParticles.hasValue()):
            return self.outputParticles
        else:
            return None

    def getCoordSampling(self):
        return self.getCoords().getMicrographs().getSamplingRate()

    def getMicSampling(self):
        return self.getInputMicrographs().getSamplingRate()

    def getBoxScale(self):
        """ Computing the sampling factor between input and output.
        We should take into account the differences in sampling rate between
        micrographs used for picking and the ones used for extraction.
        The downsampling factor could also affect the resulting scale.
        """
        samplingPicking = self.getCoordSampling()
        samplingExtract = self.getMicSampling()
        f = float(samplingPicking) / samplingExtract
        return f / self._getDownFactor() if self._doDownsample() else f

    def getEven(self, boxSize):
        return Integer(int(int(boxSize)/2+0.75)*2)

    def getBoxSize(self):
        # This function is needed by the wizard and for auto-boxSize selection
        return self.getEven(self.getCoords().getBoxSize()*FACTOR_BOXSIZE)

    def _getOutputImgMd(self):
        return self._getPath('images.xmd')

    def createParticles(self, item, row):
        from ..convert import rowToParticle
        
        particle = rowToParticle(row, readCtf=self._useCTF())
        coord = particle.getCoordinate()
        item.setY(coord.getY())
        item.setX(coord.getX())
        particle.setCoordinate(item)
        self.imgSet.append(particle)
        item._appendItem = False

    def readPartsFromMics(self, micList, outputParts):
        """ Read the particles extract for the given list of micrographs
        and update the outputParts set with new items.
        """
        p = Particle()
        # A Set created this round has stored nothing yet: asking it for ids
        # fails instead of returning none.
        durableIds = (outputParts.getIdSet()
                      if hasattr(outputParts, 'getIdSet') and outputParts.getSize()
                      else set())
        boxScale = self.getBoxScale()
        for mic in micList:
            # A micrograph is published whole or not at all: its particles
            # are kept apart until its whole file has been read.
            micParticles = []
            try:
                # We need to make this dict because there is no ID in the .xmd file
                coordDict = {}
                for coord in self.coordDict[mic.getObjId()]:
                    pos = self._getPos(coord)
                    if pos in coordDict:
                        print("WARNING: Ignoring duplicated coordinate: %s, id=%s" %
                              (coord.getObjId(), pos))
                    coordDict[pos] = coord

                added = set() # Keep track of added coords to avoid duplicates
                fnMicXmd = self._getMicXmd(mic)
                if not exists(fnMicXmd):
                    raise RuntimeError("Extracted particle metadata is missing for micrograph %s: %s" % (mic.getMicName(), fnMicXmd))
                if exists(fnMicXmd):
                    for row in md.iterRows(fnMicXmd):
                        pos = (row.getValue(md.MDL_XCOOR), row.getValue(md.MDL_YCOOR))
                        coord = coordDict.get(pos, None)
                        if coord is not None and coord.getObjId() not in added:
                            # scale the coordinates according to particles
                            # dimension - a copy, so reading this micrograph
                            # again does not scale them twice.
                            coord = coord.clone()
                            coord.scale(boxScale)
                            p.copyObjId(coord)
                            p.setLocation(xmippToLocation(row.getValue(md.MDL_IMAGE)))
                            p.setCoordinate(coord)
                            p.setMicId(mic.getObjId())
                            p.setCTF(mic.getCTF())
                            # adding the variance and Gini coeff. value of the mic zone
                            setXmippAttributes(p, row, md.MDL_SCORE_BY_VAR)
                            setXmippAttributes(p, row, md.MDL_SCORE_BY_GINI)
                            setXmippAttributes(p, row, md.MDL_LOCAL_AVERAGE)
                            if row.containsLabel(md.MDL_ZSCORE_DEEPLEARNING1):
                                setXmippAttributes(p, row, md.MDL_ZSCORE_DEEPLEARNING1)

                            # disabled particles (in metadata) should not add to the
                            # final set
                            if row.getValue(md.MDL_ENABLED) > 0:
                                if coord.getObjId() in durableIds:
                                    continue
                                micParticles.append(p.clone())
                                added.add(coord.getObjId())
            except Exception as e:
                # A single micrograph with a corrupted/truncated .xmd
                # must not crash the whole batch (and hence the whole
                # protocol) - skip just its particles and keep
                # processing the rest.
                # Not raised: pwem would drop the particles of every
                # micrograph after this one in the batch.
                self.error(
                    "Micrograph with id %d failed while reading its "
                    "extracted particles (%s); skipping it."
                    % (mic.getObjId(), e)
                )
                self._failedExtractMicIds().add(mic.getObjId())
                continue

            for particle in micParticles:
                outputParts.append(particle)

    def _failedExtractMicIds(self):
        """Micrographs of this run whose particles could not be read; not
        published, so Continue extracts them again."""
        return self.__dict__.setdefault('_failedExtractMicIdsSet', set())

    def _failIfEveryExtractionFailed(self, handledMicIds):
        """A failed micrograph is left out; the run fails only when that
        happened to every micrograph."""
        failed = self._failedExtractMicIds()
        output = getattr(self, 'outputParticles', None)

        if (failed and set(handledMicIds) <= failed
                and (output is None or output.getSize() == 0)):
            raise Exception("Extraction failed for every one of the %d "
                            "micrographs; see the errors above. Continue "
                            "extracts them again." % len(failed))

    def _getMicPos(self, mic):
        """ Return the corresponding .pos file for a given micrograph. """
        micBase = pwutils.removeBaseExt(mic.getFileName())
        # Scoped by id: two micrographs from different folders can share
        # a base name and would otherwise write the same file.
        return self._itemScopedPath(mic, micBase + ".pos")

    def _getMicXmd(self, mic):
        """ Return the corresponding .xmd with extracted particles
        for this micrograph. """
        micBase = pwutils.removeBaseExt(mic.getFileName())
        return self._itemScopedPath(mic, micBase + ".xmd")

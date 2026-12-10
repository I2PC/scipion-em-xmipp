# **************************************************************************
# *
# * Authors:     J.M. De la Rosa Trevin (jmdelarosa@cnb.csic.es)
# *              Roberto Marabini (roberto@cnb.csic.es)
# *              Tomas Majtner (tmajtner@cnb.csic.es)  -- streaming version
# *              Amaya Jimenez (ajimenez@cnb.csic.es)
# *              Daniel Marchan (da.marchan@cnb.csic.es)  --refactor streaming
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

from datetime import datetime
from cmath import rect, phase
from math import radians, degrees
import time

from pyworkflow import VERSION_3_0
from pwem.objects import SetOfCTF, SetOfMicrographs
from pyworkflow.object import Set, Integer, Pointer
import pyworkflow.protocol.params as params
import pyworkflow.utils as pwutils

from pwem.protocols import ProtCTFMicrographs
from pwem.emlib.metadata import Row
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.constants import MODE_RESUME
from pyworkflow import BETA, UPDATED, NEW, PROD

from pwem import emlib
from xmipp3.convert import ctfModelToRow, micrographToRow, ALIGN_NONE, setXmippAttribute, getScipionObj
from xmipp3.protocols.protocol_streaming_base import XmippStreamingBase
from xmipp3.protocols.monitor_limits import MonitorLimitsMixin, limitValue

ACCEPTED = 'Accepted'
DISCARDED = 'Discarded'
INPUT1 = 1
INPUT2 = 2

OUTPUT_CTF =  "outputCTF"
OUTPUT_MICS = "outputMicrographs"
OUTPUT_CTF_DISCARDED = "outputCTFDiscarded"
OUTPUT_MICS_DISCARDED = "outputMicrographsDiscarded"

class XmippProtCTFConsensus(MonitorLimitsMixin, XmippStreamingBase, ProtStreamingBase, ProtCTFMicrographs):
    """
    Protocol to make a selection of meaningful CTFs in basis of the defocus
    values, the astigmatism, the resolution, other Xmipp parameters, and
    the agreement with a secondary CTF for the same set of micrographs.

    AI Generated:

    ## Overview

    The CTF Consensus protocol evaluates the quality of estimated CTF
    parameters and separates reliable micrographs from questionable ones. Its
    main purpose is to retain micrographs whose CTF estimation is physically
    plausible and internally consistent, while discarding those that are likely
    to be inaccurate or of poor quality.

    In practical cryo-EM workflows, this protocol is typically used after CTF
    estimation and before particle picking, extraction, or downstream
    reconstruction. At this stage, a poor CTF fit can propagate problems
    throughout the workflow, reducing alignment accuracy and ultimately
    limiting map quality. For that reason, a careful selection of CTFs is one
    of the most important quality-control steps in single-particle analysis.

    For a biological user, this protocol offers two complementary strategies.
    First, it can filter CTFs using standard criteria such as defocus range,
    astigmatism, and estimated resolution. Second, it can compare two
    independent CTF estimations of the same micrographs and evaluate their
    agreement. This second option is especially valuable when one wants a more
    robust selection than that provided by a single estimation program alone.

    ## Inputs and General Workflow

    The protocol requires as input a **set of CTF estimations** associated with
    a set of micrographs. These CTFs are evaluated against a set of user-defined
    criteria. Micrographs whose CTFs satisfy all selected criteria are placed
    in the accepted output, while those that fail one or more conditions are
    placed in a discarded output.

    Optionally, the protocol can also use a **secondary CTF estimation** for
    the same micrographs. In this mode, the protocol computes a consensus score
    describing how well both estimations agree. If the disagreement is too
    large, the micrograph is rejected even if the primary estimation alone
    looks acceptable.

    The result is therefore not only a filtered set of CTFs, but also a
    filtered set of micrographs, split into accepted and discarded subsets.

    ## Defocus Selection

    Defocus is one of the most basic and informative CTF parameters. The
    protocol allows the user to define a minimum and maximum defocus range,
    in Angstroms. Any micrograph whose estimated defocus falls outside this
    interval is discarded.

    Biologically and experimentally, this is useful because micrographs
    acquired with extremely low or extremely high defocus may be unsuitable
    for the intended analysis. Very low defocus may reduce contrast and make
    particle detection difficult, whereas very high defocus can degrade
    high-resolution information and complicate accurate correction.

    In routine work, the appropriate range depends on the acquisition strategy
    of the dataset. A narrow range is suitable when acquisition conditions were
    tightly controlled. A wider range is safer when the dataset comes from
    heterogeneous sessions or older collections.

    ## Astigmatism and Astigmatism Percentage

    The protocol can also evaluate the magnitude of astigmatism, defined by the
    difference between the two principal defocus values. Large astigmatism
    often indicates problems in microscope alignment, specimen preparation,
    or CTF fitting.

    Two related criteria are available. One is the absolute astigmatism,
    expressed in Angstroms. The other is the astigmatism percentage, which
    normalizes the astigmatism by the average defocus. This relative measure is
    often more informative because it accounts for the overall defocus level
    of the micrograph.

    From a practical perspective, the astigmatism percentage is particularly
    useful when comparing micrographs across a wide defocus range. A moderate
    absolute astigmatism may be acceptable at high defocus but problematic at
    low defocus. For this reason, many users find the percentage threshold more
    robust than the absolute threshold alone.

    ## Resolution Threshold

    The estimated CTF resolution is another common selection criterion. The
    protocol allows the user to define a resolution threshold in Angstroms, and
    any CTF estimate worse than this threshold is discarded.

    This parameter should be interpreted carefully. It does not mean that the
    corresponding micrograph will necessarily support that resolution in the
    final reconstruction, but it does provide an indication of how well the CTF
    oscillations are fitted. Poor estimated resolution often reflects low
    signal, contamination, ice problems, drift, or inaccurate fitting.

    In routine biological work, this parameter is often one of the most useful
    global indicators of micrograph quality. However, it should not be
    interpreted in isolation. Some micrographs may have a modest CTF fit but
    still contribute valuable particles, especially in difficult datasets.

    ## Xmipp-Specific Criteria

    When the CTF estimation has been performed with Xmipp, the protocol can use
    a set of additional internal quality indicators. These include measures
    related to the position of the first zero, the balance of astigmatism, the
    correlation between experimental and estimated CTF oscillations, the CTF
    margin, iceness, and non-astigmatic validity.

    These parameters are more specialized than defocus or resolution and are
    usually most helpful when one wants a more stringent and technically
    informed selection. In particular, they can help detect micrographs with
    suspicious CTF fits even when the standard global parameters still
    appear acceptable.

    For most biological users, these criteria are best seen as refinement tools
    rather than the first line of filtering. A reasonable strategy is to begin
    with general thresholds and use the Xmipp-specific criteria only if the
    dataset still contains questionable micrographs or if particularly high
    data quality is required.

    ## Consensus Between Two CTF Estimations

    One of the most powerful features of this protocol is the possibility of
    comparing two independent CTF estimations of the same micrographs. In this
    mode, the protocol calculates a **consensus resolution**, which measures
    the resolution at which the phase difference between the two CTF models
    becomes significant.

    Conceptually, if two independent estimations agree well up to a certain
    resolution, confidence in the CTF assignment increases. If they diverge at
    relatively low resolution, the estimation is likely unreliable. The user
    can define a minimum consensus resolution, and any micrograph failing this
    agreement criterion is discarded.

    This consensus approach is especially valuable in difficult datasets, such
    as those with low contrast, thick ice, strong contamination, or subtle
    fitting ambiguities. It is also useful when validating a new CTF estimation
    procedure against a more established one.

    ## Averaging or Preserving Metadata in Consensus Mode

    When using two CTF inputs, the protocol offers different ways to handle the
    resulting metadata. One option is to keep the primary CTF parameters
    unchanged while simply annotating the output with agreement statistics
    relative to the secondary estimation. Another option is to average common
    metadata such as defocus and astigmatism angle between the two estimations.

    Averaging may be useful when both estimations are of comparable quality and
    one wants a consensus description rather than privileging one method.
    However, in many practical workflows it is safer to preserve the primary
    metadata and use the secondary estimation only as a validation reference.

    The protocol can also include all metadata from the secondary CTF in the
    output, which can be useful for later inspection or troubleshooting.

    ## Outputs and Their Interpretation

    The protocol generates up to four outputs: accepted CTFs, accepted
    micrographs, discarded CTFs, and discarded micrographs. This separation is
    very helpful because it allows the user not only to continue processing
    with the accepted subset, but also to inspect the rejected subset and
    understand why those micrographs were excluded.

    In consensus mode, the output CTFs may also contain additional attributes
    describing the agreement between the two estimations, such as consensus
    resolution, defocus differences, angle differences, and secondary quality
    measures.

    From a biological perspective, the accepted set should represent the
    subset of micrographs most likely to support reliable downstream analysis.
    The discarded set is equally informative, since it often reveals recurring
    acquisition or sample problems such as poor ice, strong astigmatism, or
    unstable focusing conditions.

    ## Practical Recommendations

    In most workflows, it is wise to begin with conservative and biologically
    reasonable criteria. Defocus range, astigmatism percentage, and estimated
    resolution usually provide a solid first pass. These parameters are easy to
    interpret and often remove the clearly problematic micrographs.

    If two CTF estimations are available, consensus filtering is highly
    recommended for important datasets. Agreement between two methods provides
    a stronger basis for acceptance than any single metric alone.

    When using stringent thresholds, users should remember that over-filtering
    can unnecessarily reduce the dataset size. This is especially relevant in
    challenging biological samples where data are already limited. It is
    therefore good practice to inspect both accepted and discarded micrographs
    visually and assess whether the chosen criteria are biologically and
    experimentally justified.

    Xmipp-specific criteria are best reserved for cases where a more refined
    discrimination is needed, or when one has experience interpreting these
    indicators.

    ## Final Perspective

    The CTF Consensus protocol is fundamentally a quality-control and selection
    tool. Its purpose is not merely to reject poor micrographs, but to provide
    a more trustworthy foundation for all subsequent cryo-EM analysis.

    For biological users, this protocol is particularly valuable because it
    transforms a set of technical CTF estimates into a practical decision:
    which micrographs are reliable enough to keep. Careful use of defocus,
    astigmatism, resolution, and consensus agreement can substantially improve
    the robustness of downstream particle processing and final structural
    interpretation.

    """
    _label = 'ctf consensus'
    _devStatus = PROD
    _lastUpdateVersion = VERSION_3_0
    _possibleOutputs = {OUTPUT_MICS: SetOfMicrographs,
                        OUTPUT_MICS_DISCARDED: SetOfMicrographs,
                        OUTPUT_CTF: SetOfCTF,
                        OUTPUT_CTF_DISCARDED: SetOfCTF
                        }

    CTF_VISIBILITY_MAX_ATTEMPTS = 3
    CTF_VISIBILITY_RETRY_DELAY = 1  # seconds


    def __init__(self, **args):
        ProtCTFMicrographs.__init__(self, **args)
        self._freqResol = {}

    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputCTF', params.PointerParam, pointerClass='SetOfCTF',
                      label="Input CTF", important=True,
                      help='Select the estimated CTF to evaluate')

        form.addParam('useDefocus', params.BooleanParam, default=True,
                      label='Use Defocus for selection',
                      help='Use this button to decide if carry out the '
                           'selection taking into account or not the defocus '
                           'values.')
        line = form.addLine('Defocus (A)', condition="useDefocus",
                            help='Minimum and maximum values for defocus in '
                                 'Angstroms.\nMicrographs out of this range '
                                 'will left out of the output.')
        line.addParam('minDefocus', params.FloatParam, default=4000,
                      label='Min')
        line.addParam('maxDefocus', params.FloatParam,
                      default=40000, label='Max')

        form.addParam('useAstigmatism', params.BooleanParam, default=False,
                      label='Use Astigmatism for selection',
                      help='Use this button to decide if carry out the '
                           'selection taking into account or not the '
                           'astigmatism value.')
        form.addParam('astigmatism', params.FloatParam, default=1000,
                      label='Astigmatism (A)', condition="useAstigmatism",
                      help='Maximum value allowed for astigmatism in '
                           'Angstroms. If the evaluated CTF has a '
                           'larger Astigmatism, it will be discarded.')

        form.addParam('useAstigmatismPercentage', params.BooleanParam, default=True,
                      label='Use Astigmatism percentage for selection',
                      help='Use this button to decide if carry out the '
                           'selection taking into account or not the '
                           'astigmatism value.')
        form.addParam('astigmatismPer', params.FloatParam, default=0.10,
                      label='Astigmatism percentage', condition="useAstigmatismPercentage",
                      help='Maximum value allowed for astigmatism '
                           'percentage (|defocus_U-defocus_V|/mean_defocus). If the evaluated CTF has a '
                           'larger Astigmatism Percentage, it will be discarded.')

        form.addParam('useResolution', params.BooleanParam, default=True,
                      label='Use Resolution for selection',
                      help='Use this button to decide if carry out the '
                           'selection taking into account or not the '
                           'resolution value.')
        form.addParam('resolution', params.FloatParam, default=17,
                      label='Resolution (A)',
                      condition="useResolution",
                      help='Minimum value for resolution in Angstroms. '
                           'If the evaluated CTF has not reached that minimum, '
                           'it will be discarded.')

        form.addSection(label='Xmipp criteria')
        form.addParam('useCritXmipp', params.BooleanParam, default=False,
                      label='Use Xmipp criteria for selection',
                      help='Use this button to decide if carrying out the '
                           'selection taking into account the Xmipp parameters.\n'
                           'Only available when Xmipp CTF estimation was used '
                           'for the _Input CTF_ or for the _Secondary CTF_.')

        form.addParam('critFirstZero', params.FloatParam, default=5,
                      condition="useCritXmipp", label='Minimum 1st zero',
                      help='Minimun value of CritFirstZero')
        line = form.addLine('First zero astigmatism', condition="useCritXmipp",
                            help='Minimum and maximum values for '
                                 'CritFirstZeroRatio')
        line.addParam('minCritFirstZeroRatio', params.FloatParam, default=0.9,
                      label='Min')
        line.addParam('maxCritFirstZeroRatio', params.FloatParam, default=1.1,
                      label='Max')
        form.addParam('critCorr', params.FloatParam, default=0.05,
                      condition="useCritXmipp", label='Correlation 1st-3rd zero',
                      help='Minimum value of correlation between 1st and 3rd zeros')
        form.addParam('critCtfMargin', params.FloatParam, default=1.5,
                      condition="useCritXmipp", label='CTF Margin',
                      help='Minimum value of CritCtfMargin')
        form.addParam('critIceness', params.FloatParam, default=1,
                      condition="useCritXmipp", label='CritIceness',
                      help='Minimum value of the iceness.')
        line = form.addLine('Non astigmatic validity',
                            condition="useCritXmipp",
                            help='Minimum and maximum values for '
                                 'CritNonAstigmaticValidity')
        line.addParam('minCritNonAstigmaticValidity', params.FloatParam,
                      default=0.3, label='Min')
        line.addParam('maxCritNonAstigmaticValidity', params.FloatParam,
                      default=9, label='Max')

        form.addSection(label='Consensus')
        form.addParam('calculateConsensus', params.BooleanParam, default=False,
                      label='Calculate Consensus Resolution',
                      help='Option for calculating consensus resolution. '
                           'The algorithm assumes that two CTF are '
                           'consistent if the phase (wave aberration function) '
                           'of the two CTFs are closer than 90 degrees.\n'
                           'The reported consensusResolution is the resolution '
                           'at which the two CTF phases differ in 90 degrees.')
        form.addParam('inputCTF2', params.PointerParam,
                      pointerClass='SetOfCTF', condition="calculateConsensus",
                      label="Secondary CTF",
                      help='CTF to be compared with reference CTF')
        form.addParam('minConsResol', params.FloatParam,
                      condition="calculateConsensus", default=15.0,
                      label='Minimum consensus resolution (A).',
                      help="Minimum value for the consensus resolution in "
                           "Angstroms.\nIf there are noticeable discrepancies "
                           "between the two estimations below this resolution, "
                           "it will be discarded.")
        form.addParam('averageDefocus', params.BooleanParam,
                      condition="calculateConsensus", default=False,
                      label='Average equivalent metadata?',
                      help='If *Yes*, making an average of those metadata present '
                           'in both CTF estimations (defocus, astigmatism angle...)\n '
                           'If *No*, the primary estimation metadata will persist.')
        form.addParam('includeSecondary', params.BooleanParam,
                      condition="calculateConsensus", default=False,
                      label='Include all secondary metadata?',
                      help='If *Yes*, all metadata in the *Secondary CTF* will '
                           'be included in the resulting CTF.\n '
                           'If *No*, only the primary metadata (plus consensus '
                           'scores) will be in the resulting CTF.')

        self._defineStreamingParams(form)
        form.addParallelSection(threads=3, mpi=1)

# --------------------------- INSERT steps functions -------------------------
    def stepsGeneratorStep(self) -> None:
        self.initializeParams()
        self.newDeps = []

        while not self.finished:
            # A failed step makes the executor stop and then join every
            # thread, this generator included: keep polling and the
            # run hangs for good with nothing left to do.
            if self._streamingMustStop():
                break

            # Limits a monitor changed while this runs judge the CTFs from now on
            self._applyMonitorLimits()
            self._checkNewInput()
            self._checkNewOutput()

            if self.finished:
                break

            self._streamingSleepOnWait()

        self._insertFunctionStep(self.createOutputStep,
                                 prerequisites=self.newDeps, needsGPU=False)

    def createOutputStep(self):
        self._closeOutputSet()

    def initializeParams(self):
        self.finished = False
        self.isStreamClosed = False
        # Important to have both:
        self.insertedIds = []
        self.acceptedIds = {}
        self.discardedIds = {}
        self._lastInputId = 0
        self._lastInputId1 = 0
        self._lastInputId2 = 0
        self._pendingInputIds1 = set()
        self._pendingInputIds2 = set()
        self.initializeRejDict()
        self.setSecondaryAttributes()

    def _insertNewCtfsSteps(self, newIds):
        deps = []
        stepId = self._insertFunctionStep(self.selectCtfStep, newIds,  needsGPU=False,
                                              prerequisites=[])
        deps.append(stepId)

        for ctfId in newIds:
            self.insertedIds.append(ctfId)

        return deps

    def _checkNewInput(self):
        if self.calculateConsensus:
            ctfsSet1 = self._loadLogicalSet(self.inputCTF)
            ctfsSet2 = self._loadLogicalSet(self.inputCTF2)

            try:
                newIds1, self._lastInputId1 = self._discoverIdsAfter(
                    ctfsSet1,
                    self._lastInputId1,
                )
                newIds2, self._lastInputId2 = self._discoverIdsAfter(
                    ctfsSet2,
                    self._lastInputId2,
                )

                producerClosed1 = ctfsSet1.isStreamClosed()
                producerClosed2 = ctfsSet2.isStreamClosed()

                knownIds1 = set(self.insertedIds).union(
                    self._pendingInputIds1,
                )
                knownIds2 = set(self.insertedIds).union(
                    self._pendingInputIds2,
                )

                newIds1, terminalConsistent1 = self._reconcileClosedStreamIds(
                    ctfsSet1,
                    newIds1,
                    knownIds1,
                    producerClosed1,
                    watermarkAttr='_lastInputId1',
                )
                newIds2, terminalConsistent2 = self._reconcileClosedStreamIds(
                    ctfsSet2,
                    newIds2,
                    knownIds2,
                    producerClosed2,
                    watermarkAttr='_lastInputId2',
                )

                self._pendingInputIds1.update(newIds1)
                self._pendingInputIds2.update(newIds2)

                newIds = sorted(
                    self._pendingInputIds1.intersection(
                        self._pendingInputIds2,
                    )
                )

                self._pendingInputIds1.difference_update(newIds)
                self._pendingInputIds2.difference_update(newIds)

                self.isStreamClosed = (
                    producerClosed1
                    and producerClosed2
                    and terminalConsistent1
                    and terminalConsistent2
                )
            finally:
                ctfsSet1.close()
                ctfsSet2.close()
        else:
            ctfSet = self._loadLogicalSet(self.inputCTF)

            try:
                newIds, self._lastInputId = self._discoverIdsAfter(
                    ctfSet,
                    self._lastInputId,
                )
                producerClosed = ctfSet.isStreamClosed()
                newIds, terminalConsistent = self._reconcileClosedStreamIds(
                    ctfSet,
                    newIds,
                    set(self.insertedIds),
                    producerClosed,
                )
                self.isStreamClosed = (
                    producerClosed
                    and terminalConsistent
                )
            finally:
                ctfSet.close()

        if (
            getattr(
                self,
                '_originalRunMode',
                self.runMode.get(),
            ) == MODE_RESUME
            and not self.insertedIds
        ):
            doneIds, _, _, _ = self._getAllDoneIds()
            doneIdsSet = set(doneIds)
            skipIds = [
                ctfId
                for ctfId in newIds
                if ctfId in doneIdsSet
            ]
            newIds = [
                ctfId
                for ctfId in newIds
                if ctfId not in doneIdsSet
            ]
            self.info(
                "Skipping CTFs with ID: %s, seems to be done"
                % skipIds
            )
            self.insertedIds = list(doneIds)

        if newIds:
            fDeps = self._insertNewCtfsSteps(newIds)
            self.newDeps.extend(fDeps)
            self.updateSteps()

        if self.calculateConsensus and self.isStreamClosed:
            self._discardUnmatchedCtfs()

    def _discardUnmatchedCtfs(self):
        """Settle the CTFs that are in only one input once both are closed.

        Only the CTFs in both inputs are compared. One in the first input
        alone is discarded, without consensus values; one in the second
        alone has no CTF to publish and is only reported. Left pending,
        they would be lost without a word.
        """
        inserted = set(self.insertedIds)
        onlyFirst = sorted(set(self._pendingInputIds1) - inserted)
        onlySecond = sorted(set(self._pendingInputIds2) - inserted)
        self._pendingInputIds1.clear()
        self._pendingInputIds2.clear()

        if onlySecond:
            self.info("CTFs with ID %s exist only in the second input and "
                      "are left out." % onlySecond)

        if not onlyFirst:
            return

        self.info("CTFs with ID %s have no counterpart in the second input "
                  "and are discarded." % onlyFirst)
        unmatched = self.__dict__.setdefault('_unmatchedCtfIds', set())

        for ctfId in onlyFirst:
            self.discardedIds[ctfId] = 'F'
            self.insertedIds.append(ctfId)
            unmatched.add(ctfId)

    def _droppedCtfIds(self):
        """CTFs that can never be published: done, but in no output."""
        return self.__dict__.setdefault('_droppedCtfIdsSet', set())

    def _stopWaitingFor(self, ctfId):
        """Whether a CTF not visible in the input(s) is waited for no more.

        While the input is open it may still turn up. Once it is closed a
        few more checks are given, and after those it is settled without
        it: polling for it would never end.
        """
        if ctfId in getattr(self, '_unmatchedCtfIds', ()):
            return True

        if not self.isStreamClosed:
            return False

        checks = self.__dict__.setdefault('_invisibleCtfChecks', {})
        checks[ctfId] = checks.get(ctfId, 0) + 1

        return checks[ctfId] > self.CTF_VISIBILITY_MAX_ATTEMPTS


    def _checkNewOutput(self):
        """ Check for already selected CTF and update the output set. """
        _, _, doneListAccepted, doneListDiscarded = self._getAllDoneIds()
        # Check for newly done items
        acceptedIds = list(self.acceptedIds)
        discardedIds = list(self.discardedIds)
        # Membership against a list is linear; these comprehensions would
        # otherwise cost O(accepted x done) on every poll.
        doneAcceptedSet = set(doneListAccepted)
        doneDiscardedSet = set(doneListDiscarded)
        newDoneAccepted = [ctfId for ctfId in acceptedIds
                           if ctfId not in doneAcceptedSet]
        newDoneDiscarded = [ctfId for ctfId in discardedIds
                            if ctfId not in doneDiscardedSet]

        firstTimeAccepted = len(doneListAccepted) == 0
        firstTimeDiscarded = len(doneListDiscarded) == 0

        if not newDoneDiscarded and not newDoneAccepted:
            allDone = (len(doneListAccepted) + len(doneListDiscarded)
                       + len(self._droppedCtfIds()))
            # We have finished when the producer stream is closed and every
            # CTF scheduled by this protocol has been persisted in an output.
            self.finished = (
                self.isStreamClosed
                and allDone == len(self.insertedIds)
            )
            if self.finished:
                self._store()
            return

        def readOrCreateOutputs(doneList, newDone, label=''):
            if len(doneList) > 0 or len(newDone) > 0:
                cSet = self._loadOutputSet(SetOfCTF, OUTPUT_CTF + label)
                mSet = self._loadOutputSet(SetOfMicrographs, OUTPUT_MICS + label)
                label = ACCEPTED if label == '' else DISCARDED
                publishedIds = self.fillOutput(cSet, mSet, newDone, label)

                return cSet, mSet, publishedIds
            return None, None, []

        ctfSet, micSet, publishedAccepted = readOrCreateOutputs(
            doneListAccepted, newDoneAccepted)
        ctfSetDiscarded, micSetDiscarded, publishedDiscarded = readOrCreateOutputs(
            doneListDiscarded, newDoneDiscarded, DISCARDED)

        # Only ids actually appended to an output Set this round may count
        # as done - a ctfId skipped by fillOutput (still not visible in the
        # input) must not be counted, or self.finished could latch True
        # while that ctfId is silently never published.
        allDone = (
            len(doneListAccepted) + len(publishedAccepted)
            + len(doneListDiscarded) + len(publishedDiscarded)
            + len(self._droppedCtfIds())
        )
        self.finished = (
            self.isStreamClosed
            and allDone == len(self.insertedIds)
        )
        streamMode = Set.STREAM_CLOSED if self.finished else Set.STREAM_OPEN

        def updateRelationsAndClose(cSet, mSet, first, label=''):

            if cSet is not None and mSet is not None:

                micsAttrName = OUTPUT_MICS + label
                self._updateOutputSet(micsAttrName, mSet, streamMode)

                # Set micrograph as pointer to protocol to prevent pointer end up as another attribute (String, Boolean,...)
                # that happens somewhere while scheduling.
                cSet.setMicrographs(Pointer(self, extended=micsAttrName))

                self._updateOutputSet(OUTPUT_CTF + label, cSet, streamMode)

                if first:
                    self._defineTransformRelation(self.inputCTF.get().getMicrographs(), mSet)
                    self._defineTransformRelation(self.inputCTF, cSet)
                    self._defineCtfRelation(mSet, cSet)

                mSet.close()
                cSet.close()

        updateRelationsAndClose(ctfSet, micSet, firstTimeAccepted)
        if publishedAccepted:
            self._markOutputIdsPersisted(
                OUTPUT_CTF,
                publishedAccepted,
            )

        updateRelationsAndClose(ctfSetDiscarded, micSetDiscarded,
                                firstTimeDiscarded, DISCARDED)
        if publishedDiscarded:
            self._markOutputIdsPersisted(
                OUTPUT_CTF_DISCARDED,
                publishedDiscarded,
            )

        self._store()  # Update the summary dictionary


    def fillOutput(self, ctfSet, micSet, newDone, label):
        if not newDone:
            return []

        inputCtfSet = self._loadLogicalSet(self.inputCTF)
        inputCtfSet2 = None

        if self.calculateConsensus:
            inputCtfSet2 = self._loadLogicalSet(self.inputCTF2)

        publishedIds = []
        try:
            for ctfId in newDone:
                # Set.getItem raises rather than returning None for a row
                # it cannot find, so check membership first - these ids
                # were already read successfully once by selectCtfStep, but
                # a momentary re-open lag is still possible.
                inFirst = ctfId in inputCtfSet
                inSecond = (not self.calculateConsensus
                            or ctfId in inputCtfSet2)

                if not (inFirst and inSecond):
                    if not self._stopWaitingFor(ctfId):
                        self.info(
                            "CTF with id %d is not visible in the input "
                            "Set right now; will retry on the next check."
                            % ctfId
                        )
                        continue

                    if not inFirst:
                        # Nothing to publish without the CTF itself; it is
                        # still done, or the run would never end.
                        self.error(
                            "CTF with id %d never became visible in the "
                            "input; it is left out." % ctfId
                        )
                        self._droppedCtfIds().add(ctfId)
                        continue

                ctf = inputCtfSet.getItem("id", ctfId).clone()
                mic = ctf.getMicrograph().clone()

                ctf.setEnabled(self._getEnable(ctfId, label))
                mic.setEnabled(self._getEnable(ctfId, label))

                # A CTF without its counterpart in the second input has no
                # consensus values: it is published without them.
                if (self.calculateConsensus and inSecond
                        and ctfId in self._freqResol):
                    ctf2 = inputCtfSet2.getItem("id", ctfId)
                    conRes = self._freqResol[ctfId]

                    setAttribute(
                        ctf,
                        '_consensus_resolution',
                        conRes,
                    )
                    setAttribute(
                        ctf,
                        '_ctf2_defocus_diff',
                        max(
                            abs(
                                ctf.getDefocusU()
                                - ctf2.getDefocusU()
                            ),
                            abs(
                                ctf.getDefocusV()
                                - ctf2.getDefocusV()
                            ),
                        ),
                    )
                    setAttribute(
                        ctf,
                        '_ctf2_defocusAngle_diff',
                        anglesDifference(
                            ctf.getDefocusAngle(),
                            ctf2.getDefocusAngle(),
                        ),
                    )

                    if ctf.hasPhaseShift() and ctf2.hasPhaseShift():
                        setAttribute(
                            ctf,
                            '_ctf2_phaseShift_diff',
                            anglesDifference(
                                ctf.getPhaseShift(),
                                ctf2.getPhaseShift(),
                            ),
                        )

                    setAttribute(
                        ctf,
                        '_ctf2_resolution',
                        ctf2.getResolution(),
                    )
                    setAttribute(
                        ctf,
                        '_ctf2_fitQuality',
                        ctf2.getFitQuality(),
                    )

                    if ctf2.hasAttribute(
                        '_xmipp_ctfmodel_quadrant'
                    ):
                        copyAttribute(
                            ctf2,
                            ctf,
                            '_xmipp_ctfmodel_quadrant',
                        )
                    else:
                        setAttribute(
                            ctf,
                            '_ctf2_psdFile',
                            ctf2.getPsdFile(),
                        )

                    if self.averageDefocus:
                        newDefocusU = 0.5 * (
                            ctf.getDefocusU()
                            + ctf2.getDefocusU()
                        )
                        newDefocusV = 0.5 * (
                            ctf.getDefocusV()
                            + ctf2.getDefocusV()
                        )
                        newDefocusAngle = averageAngles(
                            ctf.getDefocusAngle(),
                            ctf2.getDefocusAngle(),
                        )
                        ctf.setStandardDefocus(
                            newDefocusU,
                            newDefocusV,
                            newDefocusAngle,
                        )

                        if (
                            ctf.hasPhaseShift()
                            and ctf2.hasPhaseShift()
                        ):
                            newPhaseShift = averageAngles(
                                ctf.getPhaseShift(),
                                ctf2.getPhaseShift(),
                            )
                            ctf.setPhaseShift(newPhaseShift)
                    else:
                        setAttribute(
                            ctf,
                            '_ctf2_defocusRatio',
                            ctf2.getDefocusRatio(),
                        )
                        setAttribute(
                            ctf,
                            '_ctf2_astigmatism',
                            abs(
                                ctf2.getDefocusU()
                                - ctf2.getDefocusV()
                            ),
                        )

                    if self.includeSecondary:
                        for attr in self.secondaryAttributes:
                            copyAttribute(
                                ctf2,
                                ctf,
                                attr,
                            )

                setAttribute(
                    ctf,
                    '_astigmatism',
                    abs(
                        ctf.getDefocusU()
                        - ctf.getDefocusV()
                    ),
                )

                astigmatismPer = abs(
                    ctf.getDefocusU()
                    - ctf.getDefocusV()
                ) / (
                    0.5
                    * (
                        ctf.getDefocusU()
                        + ctf.getDefocusV()
                    )
                )

                setAttribute(
                    ctf,
                    '_astigmatismPercentage',
                    astigmatismPer,
                )

                ctfSet.append(ctf)
                micSet.append(mic)
                publishedIds.append(ctfId)
        finally:
            inputCtfSet.close()

            if inputCtfSet2 is not None:
                inputCtfSet2.close()

        return publishedIds

    def setSecondaryAttributes(self):
        if self.calculateConsensus and self.includeSecondary:
            item = self.inputCTF.get().getFirstItem()
            ctf1Attr = set(item.getObjDict().keys())

            item = self.inputCTF2.get().getFirstItem()
            ctf2Attr = set(item.getObjDict().keys())
            self.secondaryAttributes = ctf2Attr - ctf1Attr
        else:
            self.secondaryAttributes = set()


    def _loadOutputSet(self, SetClass, outputName):
        suffixByOutputName = {OUTPUT_CTF: '', OUTPUT_MICS: '', OUTPUT_CTF_DISCARDED: 'Discarded', OUTPUT_MICS_DISCARDED: 'Discarded'}
        if outputName not in suffixByOutputName:
            raise ValueError("Unknown CTFConsensus output: %s" % outputName)

        suffix = suffixByOutputName[outputName]

        # Reuse an already-published logical output before validating the
        # concrete SetClass. This is important for resume/tests and keeps
        # output identity tied to the protocol output name, not to storage.
        if getattr(self, outputName, None) is not None:
            outputSet, _ = self._loadOrCreateOutputSet(outputName, SetClass, suffix)
            return outputSet

        if not (issubclass(SetClass, SetOfCTF) or issubclass(SetClass, SetOfMicrographs)):
            raise TypeError("Unsupported CTFConsensus output Set class: %s" % SetClass)

        outputSet, created = self._loadOrCreateOutputSet(outputName, SetClass, suffix)
        if created:
            inputCtfSet = self._loadLogicalSet(self.inputCTF)
            try:
                micSet = inputCtfSet.getMicrographs()
                if issubclass(SetClass, SetOfMicrographs):
                    outputSet.copyInfo(micSet)
                else:
                    outputSet.setMicrographs(micSet)
            finally:
                inputCtfSet.close()

        return outputSet







    def _ctfToMd(self, ctf, ctfMd):
        """ Write the proper metadata for Xmipp from a given CTF """
        ctfMd.clear()
        ctfRow = Row()
        ctfModelToRow(ctf, ctfRow)
        micrographToRow(ctf.getMicrograph(), ctfRow,
                                       alignType=ALIGN_NONE)
        ctfRow.addToMd(ctfMd)

    def initializeRejDict(self):
        self.discDict = {'defocus': 0,
                         'astigmatism': 0,
                         'astigmatismPer': 0,
                         'singleResolution': 0,
                         '_xmipp_ctfCritFirstZero': 0,
                         '_xmipp_ctfCritfirstZeroRatio': 0,
                         '_xmipp_ctfCritCorr13': 0,
                         '_xmipp_ctfCritIceness': 0,
                         '_xmipp_ctfCritCtfMargin': 0,
                         '_xmipp_ctfCritNonAstigmaticValidty': 0,
                         'consensusResolution': 0
                         }
        for k in self.discDict:
            setattr(self, "rejBy"+k, Integer(0))
        self._store()

    def selectCtfStep(self, ctfIds):
        # Depending on the flags selected by the user, we set the values
        # of the params to compare with.
        minDef, maxDef = self._getDefociValues()
        maxAstig = self._getMaxAstisgmatism()
        maxAstigPer = self._getMaxAstigmatismPer()
        minResol = self._getMinResol()

        inputCtfSet = self._loadLogicalSet(self.inputCTF)
        inputCtfSet2 = None

        if self.calculateConsensus:
            inputCtfSet2 = self._loadLogicalSet(self.inputCTF2)

        def compareValue(ctf, label, comp, crit):
            """
            Return True when the CTF attribute does not satisfy the criterion.
            """
            if hasattr(ctf, label):
                if comp == 'lt':
                    discard = getattr(ctf, label).get() < crit
                elif comp == 'bt':
                    discard = getattr(ctf, label).get() > crit
                else:
                    raise Exception("'comp' must be either 'lt' or 'bt'.")
            else:
                print("%s not found. Skipping evaluation on that." % label)
                return False

            if discard:
                self.discDict[label] += 1

            return discard

        try:
            for ctfId in ctfIds:
                # Set.getItem raises rather than returning None for a row
                # it cannot find, so check membership first - a ctfId just
                # discovered via the id watermark may not be selectable yet
                # when the Set is not backed by a local file.
                for attempt in range(self.CTF_VISIBILITY_MAX_ATTEMPTS):
                    if attempt > 0:
                        time.sleep(self.CTF_VISIBILITY_RETRY_DELAY)
                        inputCtfSet.close()
                        inputCtfSet = self._loadLogicalSet(self.inputCTF)
                        if inputCtfSet2 is not None:
                            inputCtfSet2.close()
                            inputCtfSet2 = self._loadLogicalSet(self.inputCTF2)

                    ctfReady = ctfId in inputCtfSet
                    ctf2Ready = (
                        not self.calculateConsensus
                        or ctfId in inputCtfSet2
                    )
                    if ctfReady and ctf2Ready:
                        break
                else:
                    self.error(
                        "CTF with id %d never became visible in the input "
                        "Set(s) after %d attempts; marking it discarded."
                        % (ctfId, self.CTF_VISIBILITY_MAX_ATTEMPTS)
                    )
                    self.discardedIds[ctfId] = 'F'
                    continue

                ctf = inputCtfSet.getItem("id", ctfId).clone()

                try:
                    defocusU = ctf.getDefocusU()
                    defocusV = ctf.getDefocusV()
                    astigm = abs(defocusU - defocusV)
                    astigmPer = abs(defocusU - defocusV) / (
                        (defocusU + defocusV) / 2
                    )
                    resol = self._getCtfResol(ctf)

                    defRangeCrit = (
                        defocusU < minDef
                        or defocusU > maxDef
                        or defocusV < minDef
                        or defocusV > maxDef
                    )
                    if defRangeCrit:
                        self.discDict['defocus'] += 1

                    astigCrit = astigm > maxAstig
                    if astigCrit:
                        self.discDict['astigmatism'] += 1

                    astigPer = astigmPer > maxAstigPer
                    if astigPer:
                        self.discDict['astigmatismPer'] += 1

                    singleResolCrit = resol > minResol
                    if singleResolCrit:
                        self.discDict['singleResolution'] += 1

                    firstCondition = (
                        defRangeCrit
                        or astigCrit
                        or singleResolCrit
                        or astigPer
                    )

                    consResolCrit = False

                    if self.calculateConsensus:
                        ctf2 = inputCtfSet2.getItem("id", ctfId)
                        freqResolConsensus = self.calculateConsensusResolution(
                            ctfId,
                            ctf,
                            ctf2,
                        )
                        consResolCrit = self.minConsResol < freqResolConsensus

                        if consResolCrit:
                            self.discDict['consensusResolution'] += 1

                        self._freqResol[ctfId] = freqResolConsensus

                    secondCondition = False

                    if self.useCritXmipp:
                        firstZero = self._getCritFirstZero()
                        minFirstZero, maxFirstZero = (
                            self._getCritFirstZeroRatio()
                        )
                        corr = self._getCritCorr()
                        iceness = self._getIceness()
                        ctfMargin = self._getCritCtfMargin()
                        minNonAstigmatic, maxNonAstigmatic = (
                            self._getCritNonAstigmaticValidity()
                        )

                        if self.xmippCTF == INPUT1:
                            ctfX = ctf
                        else:
                            ctfX = ctf2

                        secondCondition = (
                            compareValue(
                                ctfX,
                                '_xmipp_ctfCritFirstZero',
                                'lt',
                                firstZero,
                            )
                            or compareValue(
                                ctfX,
                                '_xmipp_ctfCritfirstZeroRatio',
                                'lt',
                                minFirstZero,
                            )
                            or compareValue(
                                ctfX,
                                '_xmipp_ctfCritfirstZeroRatio',
                                'bt',
                                maxFirstZero,
                            )
                            or compareValue(
                                ctfX,
                                '_xmipp_ctfCritCorr13',
                                'lt',
                                corr,
                            )
                            or compareValue(
                                ctfX,
                                '_xmipp_ctfCritIceness',
                                'bt',
                                iceness,
                            )
                            or compareValue(
                                ctfX,
                                '_xmipp_ctfCritCtfMargin',
                                'lt',
                                ctfMargin,
                            )
                            or compareValue(
                                ctfX,
                                '_xmipp_ctfCritNonAstigmaticValidty',
                                'lt',
                                minNonAstigmatic,
                            )
                            or compareValue(
                                ctfX,
                                '_xmipp_ctfCritNonAstigmaticValidty',
                                'bt',
                                maxNonAstigmatic,
                            )
                        )

                    if firstCondition or consResolCrit or secondCondition:
                        self.discardedIds[ctfId] = 'F'
                    else:
                        if ctf.isEnabled():
                            self.acceptedIds[ctfId] = 'T'
                        else:
                            self.acceptedIds[ctfId] = 'F'

                    for k, v in self.discDict.items():
                        setattr(self, "rejBy" + k, Integer(v))
                except Exception as e:
                    # A single CTF with corrupted/unexpected values must
                    # not crash the whole batch step (and hence the whole
                    # protocol) - discard just this CTF and keep
                    # evaluating the rest.
                    self.error(
                        "CTF with id %d failed while evaluating consensus "
                        "criteria (%s); marking it discarded."
                        % (ctfId, e)
                    )
                    self.discardedIds[ctfId] = 'F'
        finally:
            inputCtfSet.close()

            if inputCtfSet2 is not None:
                inputCtfSet2.close()

    def calculateConsensusResolution(self, ctfId, ctf1, ctf2):
        md1 = emlib.MetaData()
        md2 = emlib.MetaData()
        try:
            self._ctfToMd(ctf1, md1)
            self._ctfToMd(ctf2, md2)
            freqResol = emlib.errorMaxFreqCTFs2D(md1, md2)
        except TypeError as exc:
            print("Error reading ctf for id:%s. %s" % (ctfId, exc))
            freqResol = 9999

        return freqResol

    def _getAllDoneIds(self):
        acceptedIds = sorted(
            self._getKnownPersistedOutputIds(
                OUTPUT_CTF,
            )
        )
        discardedIds = sorted(
            self._getKnownPersistedOutputIds(
                OUTPUT_CTF_DISCARDED,
            )
        )

        doneIds = acceptedIds + discardedIds
        sizeOutput = len(acceptedIds) + len(discardedIds)

        return (
            doneIds,
            sizeOutput,
            acceptedIds,
            discardedIds,
        )

    def _citations(self):
        return ['Marabini2014a']

    def _summary(self):

        if not (hasattr(self, "outputCTF") or hasattr(self, "outputCTFDiscarded")):
            return ['No CTF processed, yet.']

        acceptedSize = (self.outputCTF.getSize()
                        if hasattr(self, "outputCTF") else 0)

        discardedSize = (self.outputCTFDiscarded.getSize()
                         if hasattr(self, "outputCTFDiscarded") else 0)

        message = ["%d/%d CTF processed (%d accepted and %d discarded)."
                   % (acceptedSize+discardedSize,
                      self.inputCTF.get().getSize(),
                      acceptedSize, discardedSize)]

        def addDiscardedStr(label):
            obj = getattr(self, "rejBy%s" % label, Integer(0))
            number = obj.get()
            return "" if number == 0 else "  (%d discarded)" % number
        if any([self.useDefocus, self.useAstigmatism, self.useResolution, self.useAstigmatismPercentage]):
            message.append("*General Criteria*:")
        if self.useDefocus:
            message.append(" - _Defocus_. Range: %.0f - %.0f %s"
                           % (self.minDefocus, self.maxDefocus,
                              addDiscardedStr('defocus')))

        if self.useAstigmatism:
            message.append(" - _Astigmatism_. Threshold: %.0f %s"
                           % (self.astigmatism,
                              addDiscardedStr('astigmatism')))

        if self.useAstigmatismPercentage:
            message.append(" - _AstigmatismPer_. Threshold: %.3f %s"
                           % (self.astigmatismPer,
                              addDiscardedStr('astigmatismPer')))

        if self.useResolution:
            message.append(" - _Resolution_. Threshold: %.2f %s"
                           % (self.resolution,
                              addDiscardedStr('singleResolution')))

        if self.useCritXmipp:
            message.append("*Xmipp criteria*:")
            message.append(" - _First zero_. Threshold: %.2f %s"
                           % (self.critFirstZero,
                              addDiscardedStr('_xmipp_ctfCritFirstZero')))
            message.append(" - _First zero astigmatism_. Range: %.2f - %.2f %s"
                           % (self.minCritFirstZeroRatio,
                              self.maxCritFirstZeroRatio,
                              addDiscardedStr('_xmipp_ctfCritfirstZeroRatio')))
            message.append(" - _Correlation Experimental-Estimated_. Threshold: "
                           "%.2f %s" % (self.critCorr,
                                        addDiscardedStr('_xmipp_ctfCritCorr13')))
            message.append(" - _CTF margin_. Threshold: %.2f %s"
                           % (self.critCtfMargin,
                              addDiscardedStr('_xmipp_ctfCritCtfMargin')))
            message.append(" - _Iceness_. Threshold: %.2f %s"
                           % (self.critIceness,
                              addDiscardedStr('_xmipp_ctfCritIceness')))
            message.append(" - _Non Astigmatic validation range_: %.2f - %.2f %s"
                           % (self.minCritNonAstigmaticValidity,
                              self.maxCritNonAstigmaticValidity,
                              addDiscardedStr('_xmipp_ctfCritNonAstigmaticValidty')))

        if self.calculateConsensus:
            def getProtocolInfo(inCtf):
                protocol = self.getMapper().getParent(inCtf)
                runName = protocol.getRunName()
                classLabel = protocol.getClassLabel()
                if runName == classLabel:
                    infoStr = runName
                else:
                    infoStr = "%s (%s)" % (runName, classLabel)

                return infoStr

            message.append("*CTF consensus*:")
            message.append(" - _Consensus resolution. Threshold_: %.2f %s"
                           % (self.minConsResol,
                              addDiscardedStr('consensusResolution')))
            message.append("   > _Primary CTF_: %s"
                           % getProtocolInfo(self.inputCTF.get()))
            message.append("   > _Reference CTF_: %s"
                           % getProtocolInfo(self.inputCTF2.get()))

        return message

    def _validate(self):
        """ The function of this hook is to add some validation before the
        protocol is launched to be executed. It should return a list of
        errors. If the list is empty the protocol can be executed.
        """
        # same micrographs in both CTF??
        errors = []
        if self.useCritXmipp.get() and not self.calculateConsensus.get():
            if self.usingXmipp(self.inputCTF.get().getFirstItem()):
                self.xmippCTF = INPUT1
            else:
                errors.append("The primary CTF input ( _Input CTF_ ) must be "
                              "estimated using the _Xmipp - CTF estimation_ "
                              "protocol.")
        if self.useCritXmipp.get() and self.calculateConsensus.get():
            if self.usingXmipp(self.inputCTF.get().getFirstItem()):
                self.xmippCTF = INPUT1
            elif self.usingXmipp(self.inputCTF2.get().getFirstItem()):
                self.xmippCTF = INPUT2
            else:
                errors.append("One of the CTF inputs ( _Input CTF_ or "
                              "_Secundary CTF_) must be estimated using the "
                              "_Xmipp - CTF estimation_ protocol.")
        errors.extend(self._validateParallelProcessing())
        return errors

    def _validateParallelProcessing(self):
        # pyworkflow's executor always reserves one thread out of
        # numberOfThreads for its own bookkeeping before handing out the
        # rest as execution slots (ThreadStepExecutor(hostConfig,
        # nThreads - 1, ...) in pyworkflow/protocol/protocol.py), and one
        # more of the remaining slots is permanently held by the streaming
        # generator step for the whole run - so at least 3 threads are
        # needed to leave a worker slot free for selectCtfStep.
        if self.numberOfThreads.get() < 3:
            return ['Please assign at least 3 threads: one is reserved by '
                    'the executor for its own bookkeeping and another is '
                    'permanently held by the streaming generator.']
        return []

    def usingXmipp(self, ctf):
        return ctf.hasAttribute('_xmipp_ctfCritFirstZero')

    def _getCtfResol(self, ctf):
        resolution = ctf.getResolution()
        if resolution is not None:
            return resolution
        else:
            return 0

    def _getEnable(self, ctfId, label):
        if label == ACCEPTED:
            enableValue = self.acceptedIds[ctfId]
        else:
            enableValue = self.discardedIds[ctfId]

        if enableValue == 'T':
            return True
        else:
            return False

    def _setMonitorLimits(self, limits):
        """ The monitor's CTF limits: the defocus range (on both defocus U and V), the astigmatism
        (|defocus U - defocus V|) and the resolution of the fit, all in A. None turns that selection off. """
        changed = []
        if 'minDefocus' in limits or 'maxDefocus' in limits:
            minDef = limitValue(limits, 'minDefocus')
            maxDef = limitValue(limits, 'maxDefocus')
            self.useDefocus.set(minDef is not None or maxDef is not None)
            # One side without limit: the same open ends the selection uses when it is off
            self.minDefocus.set(minDef if minDef is not None else 0)
            self.maxDefocus.set(maxDef if maxDef is not None else 1000000)
            changed += [self.useDefocus, self.minDefocus, self.maxDefocus]
        if 'maxAstigmatism' in limits:
            astig = limitValue(limits, 'maxAstigmatism')
            self.useAstigmatism.set(astig is not None)
            if astig is not None:
                self.astigmatism.set(astig)
            changed += [self.useAstigmatism, self.astigmatism]
        if 'maxResolution' in limits:
            resol = limitValue(limits, 'maxResolution')
            self.useResolution.set(resol is not None)
            if resol is not None:
                self.resolution.set(resol)
            changed += [self.useResolution, self.resolution]
        return changed

    def _getDefociValues(self):
        if not self.useDefocus:
            return 0, 1000000
        else:
            return self.minDefocus.get(), self.maxDefocus.get()

    def _getMaxAstigmatismPer(self):
        if not self.useAstigmatismPercentage:
            return 0.1
        else:
            return self.astigmatismPer.get()

    def _getMaxAstisgmatism(self):
        if not self.useAstigmatism:
            return 10000000
        else:
            return self.astigmatism.get()

    def _getMinResol(self):
        if not self.useResolution:
            return 1000000
        else:
            return self.resolution.get()

    def _getIceness(self):
        return self.critIceness.get()

    def _getCritFirstZero(self):
        return self.critFirstZero.get()

    def _getCritFirstZeroRatio(self):
        return self.minCritFirstZeroRatio.get(),\
               self.maxCritFirstZeroRatio.get()

    def _getCritCorr(self):
        return self.critCorr.get()

    def _getCritCtfMargin(self):
        return self.critCtfMargin.get()

    def _getCritNonAstigmaticValidity(self):
        return (self.minCritNonAstigmaticValidity.get(),
                self.maxCritNonAstigmaticValidity.get())


def averageAngles(angle1, angle2):
    c1 = rect(1, radians(angle1*2))
    c2 = rect(1, radians(angle2*2))
    return degrees(phase((c1 + c2)*0.5))/2


def anglesDifference(angle1, angle2):
    if (angle1 > angle2) == (abs(angle2 - angle1) > 90):
        aux = angle1
        angle1 = angle2
        angle2 = aux
    return (angle1 - angle2) % 180


def setAttribute(obj, label, value):
    if value is None:
        return
    setattr(obj, label, getScipionObj(value))


def copyAttribute(src, dst, label, default=None):
    setAttribute(dst, label, getattr(src, label, default))

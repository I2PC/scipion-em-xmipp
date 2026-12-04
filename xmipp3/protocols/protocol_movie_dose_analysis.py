# **************************************************************************
# *
# * Authors:     Carlos Oscar S. Sorzano (coss@cnb.csic.es)
# *              Daniel Marchán Torres (da.marchan@cnb.csic.es)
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
import matplotlib.pyplot as plt
import numpy as np
import os
import copy
import time

from pyworkflow import VERSION_3_0
from pyworkflow.object import Set
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.params import (PointerParam, IntParam, FloatParam, LEVEL_ADVANCED, GT)
from pyworkflow.utils.properties import Message
import pyworkflow.protocol.constants as cons
from pyworkflow import UPDATED, PROD

from pwem.emlib.image import ImageHandler
from pwem.objects import SetOfMovies
from pwem.protocols import ProtProcessMovies

from xmipp3.convert import getScipionObj
from xmipp3.protocols.protocol_streaming_base import XmippStreamingMoviesMixin

THRESHOLD = 2
OUTPUT_MOVIES = "outputMovies"
OUTPUT_MOVIES_DISCARDED = "outputMoviesDiscarded"

class XmippProtMovieDoseAnalysis(XmippStreamingMoviesMixin, ProtStreamingBase, ProtProcessMovies):
    """
    Analyzes the electron dose applied throughout a movie acquisition. This
    protocol helps assess dose accumulation and its effects on image quality,
    providing information essential for dose weighting and optimizing
    reconstruction.

    AI Generated

    ## Overview

    The Movie Dose Analysis protocol evaluates whether the electron dose in a set
    of movies is consistent across the acquisition.

    In cryo-EM, the electron dose per frame is a key acquisition parameter. If the
    dose is too low, the frames may have insufficient signal for reliable alignment
    and later processing. If the dose is too high, the specimen may suffer stronger
    radiation damage. More importantly for this protocol, if the dose changes
    unexpectedly during data collection, some movies may not be directly comparable
    with the rest of the dataset.

    This protocol estimates an experimental dose value for each movie by measuring
    the average intensity in selected frames. It then compares each movie with a
    global reference dose. Movies whose estimated dose differs too much from the
    reference are separated into a discarded output set, while movies within the
    accepted interval are kept in the accepted output set.

    The protocol is therefore a quality-control step for detecting possible dose
    inconsistencies, acquisition instabilities, or incorrectly recorded dose
    metadata.

    ## Inputs and General Workflow

    The main input is a set of movies.

    For each movie, the protocol reads a few representative frames and estimates
    the mean dose per square angstrom from their average image intensity and the
    movie sampling rate.

    After enough movies have been processed, the protocol estimates a global
    reference dose. If a dose per frame is available in the acquisition metadata,
    the protocol compares it with the experimentally estimated dose. If the two
    values are compatible, the metadata value is used. If they differ too much, the
    protocol uses the experimental median instead.

    Each movie is then compared with the global reference dose. Movies inside the
    allowed percentage interval are accepted. Movies outside the interval are
    discarded.

    The protocol also generates dose-analysis plots showing dose values and dose
    differences over time.

    ## Input Movies

    The **Input movies** parameter should point to the movie set to be evaluated.

    The protocol assumes that the movie files can be read frame by frame. For each
    movie, it reads representative frames from the beginning, middle, and end of
    the exposure, and uses their mean intensity to estimate dose-related
    statistics.

    The input movie set may be static or streaming. In streaming mode, the protocol
    updates its analysis as new movies arrive.

    This protocol does not align movies and does not correct them. It only
    evaluates dose consistency.

    ## Experimental Dose Estimation

    For each movie, the protocol estimates the mean dose from selected frames.

    Conceptually, it reads three frames:

    - the first frame;
    - a middle frame;
    - the last frame.

    For each frame, it computes the mean pixel value and converts it into an
    estimated dose per square angstrom using the sampling rate. The protocol then
    computes basic statistics across these frame estimates: mean, standard
    deviation, minimum, and maximum.

    The resulting mean value is used as the movie-level dose estimate.

    This is a practical quality-control estimate. It is not intended to replace a
    full physical detector calibration, but it can detect strong inconsistencies in
    dose behavior across a dataset.

    ## Global Reference Dose

    The protocol needs a global reference dose to decide whether each movie is
    consistent with the dataset.

    If the input movie metadata contain a valid dose-per-frame value, the protocol
    initially considers this value as the expected reference. However, it also
    estimates an experimental median dose from a sample of movies.

    If the metadata dose and the experimental median agree closely, the metadata
    dose is used as the reference. If they disagree beyond an internal tolerance,
    the protocol switches to the experimental median and reports that the provided
    dose per frame does not match the measured one.

    This behavior is useful because dose metadata may sometimes be missing,
    incorrect, or inconsistent with the actual recorded images.

    ## Samples to Estimate the Median Dose

    The **Samples to estimate the median dose** parameter defines how many movies
    are used before the protocol establishes the initial experimental global
    median.

    By default, the protocol waits until 20 movies have been measured. This avoids
    making acceptance decisions from too few examples.

    A larger value gives a more stable estimate of the global dose, but delays the
    start of accepted/discarded output production. A smaller value allows earlier
    classification of movies, but the reference dose may be less robust.

    In streaming workflows, this parameter is especially important because the
    protocol must estimate the reference dose while data are still arriving.

    ## Maximum Percentage Difference

    The **Maximum percentage difference** parameter defines the accepted interval
    around the global reference dose.

    For example, with a value of 5%, a movie is accepted if its estimated dose is
    within ±5% of the global reference dose. Movies outside this interval are
    discarded.

    A smaller percentage makes the protocol stricter and more sensitive to dose
    changes. A larger percentage is more permissive and may be preferable when
    small dose fluctuations are expected or when the estimate is noisy.

    The default value is intended to detect clear dose inconsistencies without
    being overly sensitive to small fluctuations.

    ## Window Step

    The **Window step** parameter controls how often the protocol evaluates whether
    there is a persistent dose anomaly over time.

    For example, with a window of 50 movies, the protocol examines the most recent
    50 dose estimates and calculates the fraction that fall outside the accepted
    dose interval.

    This is useful because a single bad movie may not indicate a serious
    acquisition problem, whereas a long sequence of abnormal movies may indicate a
    persistent issue, such as a change in beam conditions, detector behavior, or
    recorded acquisition settings.

    ## Maximum Faulty Percentage

    The **Maximum faulty percentage** parameter defines when a warning should be
    issued for a time window.

    If the percentage of movies outside the accepted dose interval within the
    current window exceeds this threshold, the protocol writes a warning. This
    indicates that the dose anomaly may be persistent rather than isolated.

    For example, if the threshold is 30%, and more than 30% of the movies in a
    window are outside the accepted dose interval, the protocol considers this a
    potential acquisition problem.

    This parameter is mainly useful in streaming or chronological acquisition
    analysis, where changes over time are important.

    ## Accepted Movies

    The **outputMovies** set contains movies whose estimated dose is within the
    accepted interval around the global reference dose.

    These movies are considered dose-consistent according to the selected
    threshold. The output movies preserve the original movie information and also
    receive additional metadata fields describing the estimated dose statistics.

    These accepted movies can be passed to downstream processing steps such as
    movie alignment, CTF estimation, particle picking, or reconstruction.

    ## Discarded Movies

    The **outputMoviesDiscarded** set contains movies whose estimated dose falls
    outside the accepted interval.

    A discarded movie is not necessarily unusable in all contexts. It means that
    its measured dose is inconsistent with the reference dose according to the
    selected threshold. The user should inspect discarded examples to determine
    whether the difference reflects a real acquisition problem, metadata error,
    detector artifact, or an overly strict threshold.

    This output is useful for troubleshooting and for documenting possible
    acquisition instabilities.

    ## Metadata Added to Movies

    For each evaluated movie, the protocol stores dose-related metadata, including:

    - the estimated mean dose per square angstrom;
    - the standard deviation of dose estimates across sampled frames;
    - the minimum and maximum estimated frame dose;
    - the percentage difference relative to the global reference dose.

    These metadata help the user understand why a movie was accepted or discarded.

    They can also be useful for later plotting, reporting, or correlating dose
    behavior with other quality indicators.

    ## Dose Analysis Plots

    The protocol generates two diagnostic plots.

    The first plot shows the estimated dose values over movie order, together with
    the global median and the upper and lower acceptance limits.

    The second plot shows the percentage difference of each movie relative to the
    global reference dose over time.

    These plots are useful for detecting trends. For example, the user may see a
    stable dose throughout acquisition, isolated outlier movies, or a sudden shift
    in dose after a particular point in the session.

    Such temporal patterns can be very informative for facility quality control and
    for diagnosing acquisition problems.

    ## Streaming Behavior

    The protocol supports streaming movie input.

    As new movies arrive, the protocol processes them in batches, estimates their
    dose statistics, and updates the accepted and discarded outputs once the global
    reference dose has been established.

    The output streams remain open while the input stream is open and are closed
    when all input movies have been processed.

    This makes the protocol suitable for online monitoring during data collection.
    It can provide early warning if the dose becomes inconsistent during a session.

    ## Practical Recommendations

    Use this protocol as an early quality-control step when dose consistency is
    important, especially in automated or streaming workflows.

    Keep the default maximum percentage difference at first. If many apparently
    good movies are discarded, consider relaxing the threshold. If subtle dose
    changes are important for the project, consider using a stricter threshold.

    Use enough samples to estimate a stable global median. Very small values may
    make the reference dose unreliable.

    Inspect the dose-analysis plots rather than relying only on the accepted and
    discarded outputs. The plots can reveal temporal trends that are not obvious
    from individual movie decisions.

    Pay attention to warnings about persistent faulty percentages within a window.
    A sustained dose anomaly may indicate a problem in the acquisition session.

    Remember that this protocol evaluates dose consistency, not all aspects of
    movie quality. A movie can have correct dose but still be poor because of
    drift, contamination, bad ice, poor gain correction, or other problems.

    ## Final Perspective

    Movie Dose Analysis is a quality-control protocol for detecting inconsistent
    electron dose across a movie dataset.

    For biological users and cryo-EM facilities, it provides a practical way to
    separate dose-consistent movies from suspicious ones, monitor dose behavior
    over time, and detect possible acquisition anomalies early.

    The protocol is especially useful in streaming workflows, where identifying
    dose problems during acquisition can help prevent large numbers of problematic
    movies from entering the downstream processing pipeline.
    """
    # FIXME: WITH .mrcs IT DOES NOT FILL THE LABELS

    _devStatus = PROD
    _label = 'movie dose analysis'
    _lastUpdateVersion = VERSION_3_0
    _possibleOutputs = {
        OUTPUT_MOVIES: SetOfMovies,
        OUTPUT_MOVIES_DISCARDED: SetOfMovies
    }

    PARALLEL_BATCH_SIZE = 8
    PLOT_UPDATE_INTERVAL = 50
    MOVIE_VISIBILITY_MAX_ATTEMPTS = 3
    MOVIE_VISIBILITY_RETRY_DELAY = 1  # seconds

    def __init__(self, **args):
        ProtProcessMovies.__init__(self, **args)
        self.stepsExecutionMode = cons.STEPS_PARALLEL
        self.finished = False
        self.stats = {}
        self.meanDoseById = {}
        self.meanDoseList = []
        self.medianDoseTemporal = []
        # Movies whose dose is already in medianDoseTemporal: the window and the
        # global median follow the acquisition order (ids), not the order in
        # which parallel steps finish.
        self._windowFedIds = set()
        # Movies whose dose could not be measured: left out of the outputs so
        # that Continue analyzes them again.
        self._failedDoseIds = set()
        self.medianDifferences = []
        self.medianDifferenceIds = []
        self.meanGlobal = 0
        self.usingExperimental = False
        self._doneIds = None
        self._acceptedIds = None
        self._discardedIds = None
        self._inputSize = None
        self._lastPlotCount = 0

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label=Message.LABEL_INPUT)

        EER_CONDITION = 'bool(inputMovies) and next(iter(inputMovies.getFiles())).endswith(".eer")'

        form.addParam('inputMovies', PointerParam, pointerClass='SetOfMovies',
                      label=Message.LABEL_INPUT_MOVS,
                      help='Select one or several movies. Dose analysis '
                           'be calculated for each one of them.')
        form.addParam('nFrames', IntParam, label='Number of EER frames',
                      condition=EER_CONDITION, default=40, validators=[GT(0, "Number of EER frames must be a positive integer (> 0).")],
                      help='Number of frames to be generated. EER files contain subframes, that will be grouped into the selected number of frames.')
        form.addParam('percentage_threshold', FloatParam, default=5,
                      label="Maximum percentage difference (%)",
                      help='By default, a difference of 5% against the median dose is used to '
                           'assume that the dose has an incorrect value.')
        form.addParam('n_samples', IntParam, default=20,
                      label="Samples to estimate the median dose", expertLevel=LEVEL_ADVANCED,
                      help='By default, 20 movies are used to '
                           'compute the global median.')
        form.addParam('window', IntParam, default=50,
                      label="Window step (movies)", expertLevel=LEVEL_ADVANCED,
                      help='By default, every 50 movies (window=50) '
                           'the percentage of incorrect dose analysis is computed to check if there '
                           'is any anomally in the dose.')
        form.addParam('percentage_window', FloatParam, default=30,
                      label="Maximum faulty percentage (%)", expertLevel=LEVEL_ADVANCED,
                      help='By default, if 30% of the movies are discarded in a window step '
                           'it assumes that the dose has an incorrect value that endures in time.')

        form.addParallelSection(threads=4, mpi=1)

    # -------------------------- STEPS functions ------------------------------
    def _prepareStreamingGenerator(self):
        """ ProtStreamingBase._insertAllSteps() only inserts the single
        resumableStepGeneratorStep (always with a fresh timestamp, so it
        reruns fully on every launch - fresh, Restart or Continue). This
        replaces the old _insertAllSteps(), which used to call
        initializeStep() directly (as a plain method call, never its own
        persisted step) before inserting the createOutputStep join-step
        placeholder; the join-step insertion itself moved to
        _finalizeStreamingGenerator, inserted only once processing is
        actually done instead of upfront with wait=True. """
        self.initializeStep()

    def _finalizeStreamingGenerator(self):
        if self._isFunctionStepFinished("createOutputStep"):
            return

        self._insertFunctionStep(self.createOutputStep, prerequisites=[])
        self.updateSteps()

    def initializeStep(self):
        inputMovies = self.inputMovies.get()

        self.samplingRate = inputMovies.getSamplingRate()

        # Important to have both:
        # Contains images that have been inserted in a Step (checkNewInput).
        self.insertedIds = []
        self._lastInputId = 0
        # Contains images that have been processed in a Step (checkNewOutput).
        self.processedIds = []
        self._doneIds = None
        self._acceptedIds = None
        self._discardedIds = None
        self._inputSize = None
        self._lastPlotCount = 0

        self.isStreamClosed = inputMovies.isStreamClosed()
        self.framesRange = inputMovies.getFramesRange()

        dosePerFrame = (
            inputMovies
            .getFirstItem()
            .getAcquisition()
            .getDosePerFrame()
        )

        if dosePerFrame != 0 and dosePerFrame is not None:
            self.dosePerFrame = dosePerFrame
        else:
            self.usingExperimental = True

        # Protocol._runSteps() always forces runMode to MODE_RESUME while
        # executing, even when the user selected Restart ("Always set to
        # resume, even if set to restart") - so self.isContinued() cannot
        # tell the two apart here. _originalRunMode preserves the action
        # actually requested by the user; only a real Continue/Resume
        # should restore in-memory scientific state (self.mu, stats,
        # dose history) from the previously persisted outputs.
        originalRunMode = getattr(self, '_originalRunMode', self.getRunMode())
        if originalRunMode == cons.MODE_RESUME:
            self._restoreRuntimeStateFromOutputs()

    def _restoreRuntimeStateFromOutputs(self):
        restored = []
        acceptedIds = set()
        discardedIds = set()

        for outputName in (OUTPUT_MOVIES, OUTPUT_MOVIES_DISCARDED):
            outputSet = getattr(self, outputName, None)
            if outputSet is None:
                continue

            loadAllProperties = getattr(outputSet, 'loadAllProperties', None)
            if callable(loadAllProperties):
                loadAllProperties()

            outputIds = acceptedIds if outputName == OUTPUT_MOVIES else discardedIds
            for movie in outputSet:
                movieId = movie.getObjId()
                outputIds.add(movieId)
                mean = movie.getAttributeValue('_MEAN_DOSE_PER_ANGSTROM2')
                diff = movie.getAttributeValue('_DIFF_TO_DOSE_PER_ANGSTROM2')
                globalMedian = movie.getAttributeValue('_GLOBAL_DOSE_PER_ANGSTROM2')
                usingExperimental = movie.getAttributeValue('_USING_EXPERIMENTAL_DOSE')
                if mean is not None:
                    restored.append((movieId, mean, diff, globalMedian, usingExperimental))

        self._acceptedIds = acceptedIds
        self._discardedIds = discardedIds
        self._doneIds = acceptedIds.union(discardedIds)
        restored.sort(key=lambda item: item[0])
        self.meanDoseById = {movieId: mean for movieId, mean, _, _, _ in restored}
        self.meanDoseList = [mean for _, mean, _, _, _ in restored]
        self.medianDoseTemporal = list(self.meanDoseList)
        self._windowFedIds = {movieId for movieId, _, _, _, _ in restored}
        self.medianDifferences = [diff for _, _, diff, _, _ in restored if diff is not None]
        self.medianDifferenceIds = [movieId for movieId, _, diff, _, _ in restored if diff is not None]

        if restored:
            _, _, _, globalMedian, usingExperimental = restored[-1]
            if globalMedian is not None:
                self.mu = globalMedian
            if usingExperimental is not None:
                self.usingExperimental = bool(usingExperimental)

    def createOutputStep(self):
        self._closeOutputSet()

    def _loadMoviesByIds(self, movieIds):
        """ Load the requested movies from the input Set, tolerating a
        transient visibility lag for a row that was just discovered (e.g.
        via the id watermark scan) but is not yet selectable - Set.getItem
        raises rather than returning None for a row it cannot find, so a
        single momentarily-invisible id must not crash the whole batch.
        A movie still missing after a few retries is left out of the
        returned dict instead of blocking the caller forever.
        """
        pendingIds = list(dict.fromkeys(movieIds))
        movies = {}

        for attempt in range(self.MOVIE_VISIBILITY_MAX_ATTEMPTS):
            if not pendingIds:
                break

            if attempt > 0:
                time.sleep(self.MOVIE_VISIBILITY_RETRY_DELAY)

            with self._lock:
                inputMovies = self._loadLogicalSet(
                    self.inputMovies,
                )

                try:
                    stillPending = []
                    for movieId in pendingIds:
                        try:
                            movie = inputMovies.getItem(
                                "id",
                                movieId,
                            )
                        except UnboundLocalError:
                            # pyworkflow Set.__getitem__ currently raises
                            # this (rather than returning None) when a
                            # logical id is not yet selectable.
                            movie = None
                        if movie is None:
                            stillPending.append(movieId)
                        else:
                            clone = getattr(movie, "clone", None)
                            movies[movieId] = (
                                clone() if callable(clone) else movie
                            )
                    pendingIds = stillPending
                finally:
                    inputMovies.close()

        if pendingIds:
            self.error(
                "Movie(s) with id %s never became visible in the input "
                "Set after %d attempts; they will be reported as failed."
                % (sorted(pendingIds), self.MOVIE_VISIBILITY_MAX_ATTEMPTS)
            )

        return movies

    def _checkNewInput(self):
        with self._lock:
            movSet = self._loadLogicalSet(self.inputMovies)

            try:
                newIds, self._lastInputId = self._discoverIdsAfter(
                    movSet,
                    getattr(self, "_lastInputId", 0),
                )

                self._inputSize = movSet.getSize()
                producerClosed = movSet.isStreamClosed()

                newIds, terminalConsistent = (
                    self._reconcileClosedStreamIds(
                        movSet,
                        newIds,
                        self.insertedIds,
                        producerClosed,
                    )
                )

                self.isStreamClosed = (
                    producerClosed
                    and terminalConsistent
                )
            finally:
                movSet.close()

        outputStep = self._getFirstJoinStep()

        if (
            getattr(self, '_originalRunMode', self.runMode.get())
            == cons.MODE_RESUME
            and not self.insertedIds
        ):
            doneIds, _, _, _ = self._getAllDoneIds()
            doneIds = list(doneIds)

            skipIds = sorted(
                set(newIds).intersection(doneIds)
            )
            newIds = sorted(
                set(newIds).difference(doneIds)
            )

            self.info(
                "Skipping Mics with ID: %s, seems to be done"
                % skipIds
            )

            self.insertedIds = doneIds

        if newIds:
            fDeps = self._insertNewMoviesSteps(newIds)

            if outputStep is not None:
                outputStep.addPrerequisites(*fDeps)

            self.updateSteps()

    def _insertNewMoviesSteps(self, newIds):
        """ Insert the processMovieStep for a given movie.
        """
        deps = []
        # Loop through the image IDs in batches
        for i in range(0, len(newIds), self.PARALLEL_BATCH_SIZE):
            batchIds = newIds[i:i + self.PARALLEL_BATCH_SIZE]
            stepId = self._insertFunctionStep(self._processMovies, batchIds, needsGPU=False,
                                          prerequisites=[])
            for movId in batchIds:
                self.insertedIds.append(movId)

            deps.append(stepId)

        return deps

    def _processMovies(self, movieIds):
        inputMovies = self._loadMoviesByIds(movieIds)
        for movieId in movieIds:
            movie = inputMovies.get(movieId)
            if movie is None:
                # Never became visible even after _loadMoviesByIds' own
                # retries. Still mark it processed (with no stats, same as
                # a failed estimatePoissonCount) so it is not permanently
                # left out of processedIds.
                self.processedIds.append(movieId)
                continue
            movieId = movie.getObjId()
            stats = self.estimatePoissonCount(movie)
            if stats:
                self.stats[movieId] = stats
                self.meanDoseById[movieId] = stats['mean']
                self.info("movie_%d_poisson_count: mean=%f stdev=%f [min=%f,max=%f]\n" %
                         (movieId, stats['mean'], stats['std'], stats['min'], stats['max']))
            self.processedIds.append(movieId)

    def estimatePoissonCount(self, movie):
        
        mean_frames = []
        filename = movie.getFileName()
        if filename.endswith(".eer"):
            # EER movies hold subframes: read them grouped into nFrames frames
            n = self.nFrames.get()
            filename += "#%d,4K,uint16" % n
        else:
            n = movie.getNumberOfFrames()
        frames = [1, (n + 1) // 2, n]
        try:
            for frame in frames:
                frame_image = ImageHandler().read("%d@%s" % (frame, filename)).getData()
                mean_dose_per_pixel = np.mean(frame_image)
                mean_dose_per_angstrom2 = mean_dose_per_pixel/ self.samplingRate**2
                mean_frames.append(mean_dose_per_angstrom2)

            stats = computeStats(np.asarray(mean_frames))
        except Exception as e:
            self.error(e)
            self.info('Skipping movie with ID: %d' %movie.getObjId())
            stats = None # If it fails, then Stats should be empty as it could not be read
        return stats

    def _loadOutputSet(self, SetClass, outputName):
        """Load or create a logical protocol output Set."""
        suffix = 'Discarded' if outputName == OUTPUT_MOVIES_DISCARDED else ''
        outputSet, created = self._loadOrCreateOutputSet(outputName, SetClass, suffix)
        if created:
            outputSet.copyInfo(self.inputMovies.get())
        return outputSet

    def _syncMeanDoseList(self):
        doseById = dict(self.meanDoseById)
        self.meanDoseList = [doseById[movieId] for movieId in sorted(doseById)]

    def _getNewDoneIds(self, doneListIds):
        # Processing steps run in parallel batches and may finish out of
        # order (or, rarely, never - e.g. a movie whose row remains
        # unreachable). A still-pending movie must not block every other,
        # already-processed, higher-id movie from being counted done: skip
        # it for this round instead of stopping there, and it will be
        # picked up on its own once it is actually processed.
        doneIds = set(doneListIds)
        insertedIds = sorted(set(self.insertedIds))
        processedIds = set(self.processedIds)
        newDone = []

        for movieId in insertedIds:
            if movieId in doneIds:
                continue

            if movieId not in processedIds:
                # Parallel batches may finish out of order. Keep this id
                # pending without blocking later ids that are already ready;
                # deterministic dose sampling is handled separately by id.
                continue

            newDone.append(movieId)

        return newDone

    def _getOrderedReadyIds(self, doneIds):
        """ The movies in acquisition order (ids) up to the first one still
        being processed: parallel steps finish out of order, and the dose
        statistics must not take later movies before earlier ones. """
        doneIds = set(doneIds)
        processedIds = set(self.processedIds)
        readyIds = []
        for movieId in sorted(set(self.insertedIds).union(doneIds)):
            if movieId not in doneIds and movieId not in processedIds:
                break
            readyIds.append(movieId)
        return readyIds

    def _getReadyDoseSamples(self, doneIds, newDone=None):
        # The first movies acquired, never the first ones to finish
        return [self.meanDoseById[movieId] for movieId in self._getOrderedReadyIds(doneIds)
                if movieId in self.meanDoseById]

    def _feedDoseWindow(self, doneIds, lower, upper):
        """ Add to the dose window, in acquisition order, the measured movies
        up to the first one still being processed; every full window updates
        the global median (experimental dose) and checks the faulty
        percentage. Returns the acceptance interval, updated or not. """
        window = self.window.get()
        for movieId in self._getOrderedReadyIds(doneIds):
            if movieId in self._windowFedIds or movieId not in self.stats:
                continue
            self._windowFedIds.add(movieId)
            self.medianDoseTemporal.append(self.stats[movieId]['mean'])
            if len(self.medianDoseTemporal) % window != 0:
                continue
            if self.usingExperimental:
                # Update the median global
                self.mu = np.median(self.medianDoseTemporal)
                lower, upper = self.getLimitIntervals()
                self.info('Updating median global to %f' % self.mu)

            windowList = self.medianDoseTemporal[-window:]
            percentage = (1 - (len([dose for dose in windowList
                                    if lower <= dose <= upper]) / len(windowList))) * 100
            self.info('The faulty percentage of this window is %f' % percentage)

            if percentage > self.percentage_window.get():
                message = ('Percentage of wrong dose in a window surpass the threshold: {}% > {}%'
                           .format(percentage, self.percentage_window.get()))
                self.info(message)
                with open(self._getExtraPath('WARNING.TXT'), 'a') as f:
                    f.write(message + ' \n')
        return lower, upper

    def _hasEnoughDoseSamples(self):
        self._syncMeanDoseList()
        doneIds, _, _, _ = self._getAllDoneIds()
        readyDoseSamples = self._getReadyDoseSamples(doneIds)
        if len(readyDoseSamples) >= self.n_samples.get():
            return True
        if not self.isStreamClosed or not self.meanDoseList:
            return False

        return len(set(doneIds).union(self.processedIds)) == self._getInputSize()

    def _checkNewOutput(self):
        doneListIds, _, _, _ = self._getAllDoneIds()
        newDone = self._getNewDoneIds(doneListIds)
        allDone = len(doneListIds) + len(newDone)
        maxMicSize = self._getInputSize()

        if self._hasEnoughDoseSamples() and not hasattr(self, 'mu'):
            readyDoseSamples = self._getReadyDoseSamples(doneListIds, newDone)
            medianDoseExperimental = np.median(readyDoseSamples[:self.n_samples.get()])
            if hasattr(self, 'dosePerFrame'):
                refDose = self.dosePerFrame
                diff = abs((medianDoseExperimental/refDose)-1) * 100
                if diff < THRESHOLD:
                   self.mu = refDose
                else:
                    self.mu = medianDoseExperimental
                    self.usingExperimental = True
                    self.info("The given dose per frame %f does not match with the experimental one %f"
                              " having a difference of %f percent. "
                              "Therefore, using the experimental as global median."
                              %(refDose, medianDoseExperimental, diff))
            else:
                self.mu = medianDoseExperimental

        if not hasattr(self, 'mu') and self.isStreamClosed and allDone == maxMicSize and not self.meanDoseList:
            # Not one movie could be analyzed. Published as discarded they
            # would count as done, and Continue would never try them again.
            raise Exception("Dose analysis failed for every one of the %d "
                            "movies; see the errors above. Continue analyzes "
                            "them again." % maxMicSize)

        if hasattr(self, 'mu'):
            # We have finished when there is not more input movies
            # (stream closed) and the number of processed movies is
            # equal to the number of inputs
            self.finished = self.isStreamClosed and allDone == maxMicSize
            streamMode = Set.STREAM_CLOSED if self.finished else Set.STREAM_OPEN

            # A movie whose dose could not be measured is left out of the
            # outputs: published as discarded it would count as done, and
            # Continue would never analyze it again.
            failedNow = [movieId for movieId in newDone if movieId not in self.stats]
            for movieId in failedNow:
                if movieId not in self._failedDoseIds:
                    self._failedDoseIds.add(movieId)
                    self.error('The dose of movie with id %d could not be measured; it is left out '
                               'and Continue analyzes it again.' % movieId)
            failedIds = set(failedNow)
            newDone = [movieId for movieId in newDone if movieId not in failedIds]

            if self.finished and failedIds:
                self.info('Movies left out because their dose could not be measured: %s'
                          % sorted(failedIds))

            if not newDone:
                # Nothing new remains to be published. In particular, the
                # executor performs one final streaming check after all steps
                # are terminal, so avoid reloading the input Set once the
                # protocol is already finished.
                if self.finished:
                    outputStep = self._getFirstJoinStep()
                    if outputStep and outputStep.isWaiting():
                        outputStep.setStatus(cons.STATUS_NEW)
                    self._store()
                return

            # Update the file with the newly done movies
            # or exit from the function if no new done movies
            self.debug('_checkNewOutput: ')
            self.debug('  doneList: %s, newDone: %s'
                        % (len(doneListIds), len(newDone)))
            self.debug('        self.isStreamClosed (%s) AND' % self.isStreamClosed)
            self.debug('   streamMode: %s' % streamMode)
            # Find the acceptance intervals
            lower, upper = self.getLimitIntervals()
            lower, upper = self._feedDoseWindow(doneListIds, lower, upper)
            self.info(f"Acceptance interval: ({lower:.4f}, {upper:.4f})")
            self.info(f"Global median: ({self.mu:.4f})")

            acceptedMovies = []
            discardedMovies = []

            inputMovies = self._loadMoviesByIds(newDone)

            for movieId in newDone:
                newMovie = inputMovies.get(movieId)
                if newMovie is None:
                    self.error(
                        'Movie with id %d could not be loaded from the '
                        'input Set; will retry on the next check.'
                        % movieId
                    )
                    continue
                newMovie.setFramesRange(self.framesRange)
                movieId = newMovie.getObjId()
                if movieId in self.stats:
                    stats = self.stats[movieId]
                    mean = stats['mean']
                    std = stats['std']
                    minDose = stats['min']
                    maxDose = stats['max']
                    diff_median = ((mean/self.mu)-1)*100

                    setAttribute(newMovie, '_DIFF_TO_DOSE_PER_ANGSTROM2', diff_median)
                    setAttribute(newMovie, '_MEAN_DOSE_PER_ANGSTROM2', mean)
                    setAttribute(newMovie, '_STD_DOSE_PER_ANGSTROM2', std)
                    setAttribute(newMovie, '_MIN_DOSE_PER_FRAME', minDose)
                    setAttribute(newMovie, '_MAX_DOSE_PER_FRAME', maxDose)

                    self.medianDifferences.append(diff_median)
                    self.medianDifferenceIds.append(movieId)
                    self.info('Movie with id %d has a mean dose per frame of %f and a diff of %f percent'
                              %(movieId, mean, diff_median))
                    if lower <= mean <= upper:
                        self.info('accepted')
                        acceptedMovies.append(newMovie)
                    else:
                        self.info('discarded')
                        discardedMovies.append(newMovie)

                if movieId in self.stats:
                    setAttribute(newMovie, '_GLOBAL_DOSE_PER_ANGSTROM2', self.mu)
                    setAttribute(newMovie, '_USING_EXPERIMENTAL_DOSE', self.usingExperimental)

            if len(acceptedMovies)>0:
                moviesSet = self._loadOutputSet(SetOfMovies, OUTPUT_MOVIES)
                for movie in acceptedMovies:
                    moviesSet.append(movie)
                self._updateOutputSet(OUTPUT_MOVIES, moviesSet, streamMode)
                self._registerDoneIds((movie.getObjId() for movie in acceptedMovies), accepted=True)
            if len(discardedMovies)>0:
                moviesSetDiscarded = self._loadOutputSet(SetOfMovies, OUTPUT_MOVIES_DISCARDED)
                for movie in discardedMovies:
                    moviesSetDiscarded.append(movie)
                self._updateOutputSet(OUTPUT_MOVIES_DISCARDED, moviesSetDiscarded, streamMode)
                self._registerDoneIds((movie.getObjId() for movie in discardedMovies), accepted=False)

            self._updateDosePlots(len(self._doneIds), lower, upper)

        if self.finished:  # Unlock createOutputStep if finished all jobs
            outputStep = self._getFirstJoinStep()
            if outputStep and outputStep.isWaiting():
                outputStep.setStatus(cons.STATUS_NEW)

        self._store()

# ------------------------- UTILS functions --------------------------------
    def _updateDosePlots(self, doneCount, lower, upper):
        if doneCount <= self._lastPlotCount:
            return
        if not self.finished and doneCount - self._lastPlotCount < self.PLOT_UPDATE_INTERVAL:
            return

        meanDoseById = dict(self.meanDoseById)
        tmpMeanDoseIds = sorted(meanDoseById)
        tmpMeanDoseList = [meanDoseById[movieId] for movieId in tmpMeanDoseIds]
        tmpMedianDifferences = copy.deepcopy(self.medianDifferences)
        tmpMedianDifferenceIds = list(self.medianDifferenceIds)
        plotDoseAnalysis(self.getDosePlot(), tmpMeanDoseList, self.mu, lower, upper, tmpMeanDoseIds)
        plotDoseAnalysisDiff(self.getDoseDiffPlot(), tmpMedianDifferences, self.percentage_threshold.get(), tmpMedianDifferenceIds)
        self._lastPlotCount = doneCount

    def _loadDoneIdsCache(self):
        acceptedIds = self._getPersistedOutputIds(
            OUTPUT_MOVIES,
        )
        discardedIds = self._getPersistedOutputIds(
            OUTPUT_MOVIES_DISCARDED,
        )
        self._acceptedIds = acceptedIds
        self._discardedIds = discardedIds
        self._doneIds = acceptedIds.union(discardedIds)

    def _getAllDoneIds(self):
        if self._doneIds is None:
            self._loadDoneIdsCache()

        return sorted(self._doneIds), len(self._doneIds), sorted(self._acceptedIds), sorted(self._discardedIds)

    def _registerDoneIds(self, movieIds, accepted):
        if self._doneIds is None:
            self._loadDoneIdsCache()

        movieIds = set(movieIds)
        if accepted:
            self._acceptedIds.update(movieIds)
        else:
            self._discardedIds.update(movieIds)
        self._doneIds.update(movieIds)

    def _getInputSize(self):
        if self._inputSize is None:
            with self._lock:
                inputSet = self._loadLogicalSet(
                    self.inputMovies,
                )

                try:
                    self._inputSize = inputSet.getSize()
                finally:
                    inputSet.close()

        return self._inputSize

    def getLimitIntervals(self):
        """ Funtion to obtain the acceptance interval limits."""
        lower = self.mu - self.mu * (self.percentage_threshold.get()/100)
        upper = self.mu + self.mu * (self.percentage_threshold.get()/100)

        return lower, upper

    def getDosePlot(self):
        return self._getExtraPath('dose_analysis_plot.png')

    def getDoseDiffPlot(self):
        return self._getExtraPath('dose_analysis_diff_plot.png')

    # --------------------------- INFO functions -------------------------------
    def _validate(self):
        errors = []
        if self.n_samples.get() <= 0:
            errors.append('Samples to estimate the median dose must be greater than zero.')
        if self.window.get() <= 0:
            errors.append('Window step must be greater than zero.')
        errors.extend(self._validateParallelProcessing())
        return errors

    def _validateParallelProcessing(self):
        if self.numberOfThreads.get() < 3:
            return ['Please assign at least 3 threads: one is reserved by the executor for its own bookkeeping and another is permanently held by the streaming generator.']
        return []

    def _summary(self):
        fnSummary = self._getPath("summary.txt")
        if not os.path.exists(fnSummary):
            summary = ["No summary information yet."]
        else:
            fhSummary = open(fnSummary, "r")
            summary = []
            for line in fhSummary.readlines():
                summary.append(line.rstrip())
            fhSummary.close()
        return summary


# --------------------- WORKERS --------------------------------------
def setAttribute(obj, label, value):
    if value is None:
        return
    setattr(obj, label, getScipionObj(value))

def computeStats(mean_frames):
    mean = np.mean(mean_frames)
    std = np.std(mean_frames)
    max_dose = np.max(mean_frames)
    min_dose = np.min(mean_frames)

    stats = {'mean': mean,
             'std': std,
             'max': max_dose,
             'min': min_dose,
             }
    return stats

def plotDoseAnalysis(filename, doseValues, medianGlobal, lower, upper, movieIds=None):
    x = movieIds if movieIds is not None else np.arange(start=1, stop=len(doseValues)+1, step=1)
    plt.figure()
    plt.scatter(x, doseValues,s=10)
    plt.axhline(y=upper, color='r', linestyle='-.', label='Upper limit dose')
    plt.axhline(y=medianGlobal, color='g', linestyle='-', label='Median dose')
    plt.axhline(y=lower, color='r', linestyle='-.', label='Lower limit dose')
    plt.xlabel("Movies ID")
    plt.ylabel("Dose (e- impacts per A²)")
    plt.title('Dose vs time')
    plt.legend()
    plt.grid()
    plt.savefig(filename)
    plt.close()

def plotDoseAnalysisDiff(filename, medianDifferences, percentageThreshold=5, movieIds=None):
    medianDiff = np.median(medianDifferences)
    x = movieIds if movieIds is not None else np.arange(start=1, stop=len(medianDifferences)+1, step=1)
    plt.figure()
    plt.scatter(x, medianDifferences, s=10)
    plt.axhline(y=percentageThreshold, color='r', linestyle='-.', label='Upper limit dose')
    plt.axhline(y=medianDiff, color='g', linestyle='-',  label='Median dose difference')
    plt.axhline(y=-percentageThreshold, color='r', linestyle='-.', label='Lower limit dose')
    plt.xlabel("Movies ID")
    plt.ylabel("Dose differences (%)")
    plt.title('Dose differences with respect to the global median vs time')
    plt.legend()
    plt.grid()
    plt.savefig(filename)
    plt.close()

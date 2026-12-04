# *****************************************************************************
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# *****************************************************************************

import json

from pyworkflow.tests import BaseTest, setupTestProject

from xmipp3.protocols.protocol_eliminate_empty_images import (
    XmippProtEliminateEmptyParticles,
    XmippProtEliminateEmptyClasses,
    ACCEPTED,
)
from xmipp3.tests.streaming_test_utils import LogicalOutputSetProbe, FreshOutputSetProbe


class _FakeCreationParticle:
    def __init__(self, objId, creation):
        self._objId = objId
        self._creation = creation

    def getObjId(self):
        return self._objId

    def getObjCreation(self):
        return self._creation


class _FakePartsSet:
    def __init__(self, items):
        self._items = list(items)
        self.closed = False

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(sorted(self._items, key=lambda p: p.getObjId()))

    def iterItems(self, orderBy='id', direction='ASC', where=None):
        items = sorted(self._items, key=lambda p: p.getObjId())
        if where and where.startswith('id IN'):
            # Batches are read back by exact id membership.
            wanted = {int(i) for i in where[where.index('(') + 1:-1].split(',')}
            items = [p for p in items if p.getObjId() in wanted]
        if direction == 'DESC':
            items = list(reversed(items))
        return iter(items)

    def loadAllProperties(self):
        pass

    def close(self):
        self.closed = True


class _FakeSet:
    def __init__(self, ids, streamClosed=False, size=None):
        self._ids = set(ids)
        self._size = len(self._ids) if size is None else size
        self._streamClosed = streamClosed
        self.loaded = False
        self.closed = False

    def __len__(self):
        return self._size

    def getSize(self):
        return self._size

    def getIdSet(self):
        return set(self._ids)

    def getUniqueValues(self, attr, where=None):
        ids = sorted(self._ids)
        if where:
            threshold = int(where.split('>')[1].strip())
            ids = [i for i in ids if i > threshold]
        return ids

    def loadAllProperties(self):
        self.loaded = True

    def isStreamClosed(self):
        return self._streamClosed

    def close(self):
        self.closed = True


class _FakeStep:
    def __init__(self, funcName, args, finished=True):
        self.funcName = funcName
        self.argsStr = json.dumps(args)
        self._finished = finished

    def isFinished(self):
        return self._finished


def _initStreamingState(prot):
    # The in-memory part of _prepareStreamingGenerator, without its
    # Resume restore (a new protocol defaults to MODE_RESUME).
    prot.lenPartsSet = 0
    prot.outputSize = 0
    prot.stepCount = 0
    prot.streamClosed = False
    prot.finished = False
    prot._lastInputId = 0
    prot._scheduledBatchIds = set()
    prot._activeBatchIndexes = set()


class TestXmippEliminateEmptyResume(BaseTest):
    """Regression tests for eliminate-empty streaming Resume handling."""

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)

    def testParticlesResumeUsesParticleOutputs(self):
        prot = self.newProtocol(XmippProtEliminateEmptyParticles)

        self.assertEqual(
            ('outputParticles', 'eliminatedParticles'),
            prot._getResumeOutputNames()
        )

    def testClassesResumeUsesAverageOutputs(self):
        prot = self.newProtocol(XmippProtEliminateEmptyClasses)

        self.assertEqual(
            ('outputAverages', 'eliminatedAverages'),
            prot._getResumeOutputNames()
        )

    def testStreamingParticleOutputReusesLogicalSetWithoutLegacySqlite(self):
        prot = self.newProtocol(XmippProtEliminateEmptyParticles)
        logicalOutput = LogicalOutputSetProbe()
        prot.outputParticles = logicalOutput
        prot.inputImages = object()
        prot._getPath = lambda baseName: '/tmp/' + baseName

        # Outputs are looked up by their logical attribute name, not by a
        # legacy SQLite file name.
        outputSet = prot._loadOutputSet(
            FreshOutputSetProbe,
            'outputParticles',
        )

        self.assertIs(outputSet, logicalOutput)
        self.assertEqual(1, logicalOutput.enableAppendCalls)
        # Input info is copied only when the output is created; a reused
        # output already carries it.
        self.assertEqual(0, logicalOutput.copyInfoCalls)

    def testParticlesRestoreStreamingStateFromPersistedOutputs(self):
        prot = self.newProtocol(XmippProtEliminateEmptyParticles)
        _initStreamingState(prot)

        accepted = _FakeSet(range(1, 8))
        eliminated = _FakeSet(range(8, 11))
        inputSet = _FakeSet(range(1, 13), streamClosed=False)

        prot.outputParticles = accepted
        prot.eliminatedParticles = eliminated
        prot.getInput = lambda: inputSet
        prot.info = lambda *args, **kwargs: None

        # The progress is now the persisted output ids plus the ids owned
        # by elimination steps already in the graph (batch 2 is still
        # unpublished), not a size/creation-time checkpoint.
        prot._restoreStreamingState([
            (1, list(range(1, 11))),
            (2, [11]),
        ])

        self.assertEqual(10, prot.outputSize)
        self.assertEqual(12, prot.lenPartsSet)
        self.assertFalse(prot.streamClosed)
        self.assertEqual(11, prot._lastInputId)
        self.assertEqual(set(range(1, 12)), prot._scheduledBatchIds)
        self.assertEqual({1, 2}, prot._activeBatchIndexes)
        self.assertTrue(accepted.loaded)
        self.assertTrue(eliminated.loaded)
        self.assertTrue(inputSet.closed)

    def testStreamingClassOutputReusesLogicalSetWithoutLegacySqlite(self):
        from unittest.mock import patch
        from pyworkflow.object import Set

        class LogicalClassSet:
            def __init__(self):
                self.enableAppendCalls = 0
                self.closed = False

            def loadAllProperties(self):
                pass

            def enableAppend(self):
                self.enableAppendCalls += 1

            def copyInfo(self, inputSet):
                self.inputSet = inputSet

            def appendFromClasses(self, inputSet, enableFunc):
                self.enableFunc = enableFunc

            def setStreamState(self, state):
                self.streamState = state

            def write(self):
                pass

            def copy(self, other, copyId=False):
                raise AssertionError(
                    'Logical class output must be reused directly, not replaced.'
                )

            def close(self):
                self.closed = True

        class FakeClass:
            def __init__(self, objId):
                self._objId = objId

            def getObjId(self):
                return self._objId

        inputSet = [FakeClass(1)]
        prot = self.newProtocol(XmippProtEliminateEmptyClasses)
        logicalOutput = LogicalClassSet()
        prot.outputClasses = logicalOutput
        prot.classesDict = {1: 10}
        prot.getInput = lambda: inputSet
        prot._getPath = lambda baseName: '/tmp/' + baseName
        prot._store = lambda *args, **kwargs: None

        with patch(
            'xmipp3.protocols.protocol_eliminate_empty_images.SetOfClasses2D',
            side_effect=AssertionError(
                'A fresh class Set must not be created when the logical output exists.'
            ),
        ):
            prot.createOutputClasses(
                'output',
                Set.STREAM_OPEN,
                {1: ACCEPTED},
            )

        self.assertEqual(1, logicalOutput.enableAppendCalls)
        self.assertTrue(logicalOutput.closed)

    def testClassesRestoreStateWithoutCountingClassOutputsTwice(self):
        prot = self.newProtocol(XmippProtEliminateEmptyClasses)
        _initStreamingState(prot)

        class ClassOutput(_FakeSet):
            def getIdSet(self):
                raise AssertionError(
                    'Class outputs must not be counted as processed items.'
                )

        acceptedAverages = _FakeSet(range(1, 9))
        eliminatedAverages = _FakeSet(range(9, 11))
        inputSet = _FakeSet(range(1, 16), streamClosed=True)

        prot.outputAverages = acceptedAverages
        prot.eliminatedAverages = eliminatedAverages

        # These outputs represent the same processed classes and must not
        # contribute again to outputSize on Resume.
        prot.outputClasses = ClassOutput(range(1, 9))
        prot.eliminatedClasses = ClassOutput(range(9, 11))

        prot.getInput = lambda: inputSet
        prot.info = lambda *args, **kwargs: None

        prot._restoreStreamingState([(1, list(range(1, 11)))])

        self.assertEqual(10, prot.outputSize)
        self.assertEqual(15, prot.lenPartsSet)
        self.assertTrue(prot.streamClosed)
        self.assertEqual(10, prot._lastInputId)

    def testCheckNewInputDoesNotScheduleSameBatchTwice(self):
        prot = self.newProtocol(XmippProtEliminateEmptyParticles)
        _initStreamingState(prot)
        prot.newDeps = []

        # Ids 1..10 are already owned by an elimination step.
        prot._scheduledBatchIds = set(range(1, 11))
        prot._lastInputId = 10

        inputStates = iter([
            _FakeSet(range(1, 13), streamClosed=False),
            _FakeSet(range(1, 13), streamClosed=False),
            _FakeSet(range(1, 16), streamClosed=True),
        ])
        currentInput = {}
        scheduled = []
        updates = []

        def nextInput():
            currentInput['set'] = next(inputStates)
            return currentInput['set']

        def insertBatch(batchIds):
            scheduled.append(list(batchIds))
            prot._scheduledBatchIds.update(batchIds)
            return []

        prot.getInput = nextInput
        prot._insertNewPartsSteps = insertBatch
        prot.updateSteps = lambda: updates.append(True)

        prot._checkNewInput()
        prot._checkNewInput()
        prot._checkNewInput()

        self.assertEqual(
            [[11, 12], [13, 14, 15]],
            scheduled,
            "Ids already owned by a scheduled batch must not be scheduled twice."
        )
        self.assertEqual(2, len(updates))
        self.assertEqual(15, prot._lastInputId)
        self.assertEqual(15, prot.lenPartsSet)
        self.assertTrue(prot.streamClosed)

    def _newEliminationProtocol(self, inputIds):
        prot = self.newProtocol(XmippProtEliminateEmptyParticles)
        _initStreamingState(prot)
        prot.fnInputMd = "/tmp/input%d.xmd"
        inputSet = _FakePartsSet([
            _FakeCreationParticle(objId, "2026-09-01 00:00:00")
            for objId in inputIds
        ])
        prot.getInput = lambda: inputSet
        return prot

    def testCheckpointIsNotAdvancedWhenEliminationJobFails(self):
        from unittest.mock import patch

        # Regression test: a batch only counts as processed once its
        # elimination job has actually completed and its items are
        # published. If the job fails, its items must not be offered for
        # publishing nor counted as done - otherwise they would be
        # silently skipped forever, on retry or on Resume.
        prot = self._newEliminationProtocol([1, 2])
        prot.prepareImages = lambda batchItems, batchIndex: _FakePartsSet(batchItems)

        def failingRunJob(*args, **kwargs):
            raise RuntimeError("simulated elimination job failure")

        prot.runJob = failingRunJob

        with patch(
            "xmipp3.protocols.protocol_eliminate_empty_images.writeSetOfParticles",
        ):
            with self.assertRaises(RuntimeError):
                prot.eliminationStep(1, [1, 2])

        # The failed step stays in the graph, unfinished.
        prot._steps = [_FakeStep('eliminationStep', [1, [1, 2]], finished=False)]
        prot._activeBatchIndexes = {1}

        self.assertEqual(
            [],
            prot._getReadyEliminationBatches(),
            "A batch whose elimination job never completed must not be "
            "offered for publishing.",
        )
        self.assertEqual(set(), prot._getPersistedProcessedIds())

    def testCheckpointAdvancesAfterEliminationJobSucceeds(self):
        from unittest.mock import patch

        prot = self._newEliminationProtocol([1, 2])
        prot.prepareImages = lambda batchItems, batchIndex: _FakePartsSet(batchItems)

        runCalls = []
        prot.runJob = lambda *args, **kwargs: runCalls.append(args)

        with patch(
            "xmipp3.protocols.protocol_eliminate_empty_images.writeSetOfParticles",
        ):
            prot.eliminationStep(1, [1, 2])

        self.assertEqual(1, len(runCalls))

        prot._steps = [_FakeStep('eliminationStep', [1, [1, 2]], finished=True)]
        prot._activeBatchIndexes = {1}
        self.assertEqual([(1, [1, 2])], prot._getReadyEliminationBatches())

        # Once its items are persisted in the outputs, the batch is done.
        prot.outputParticles = _FakeSet([1])
        prot.eliminatedParticles = _FakeSet([2])
        self.assertEqual([], prot._getReadyEliminationBatches())
        self.assertEqual({1, 2}, prot._getPersistedProcessedIds())

    def testEliminationStepFiltersInputByIdNotCreationTime(self):
        from unittest.mock import patch

        # Regression test: the previous creation-timestamp watermark had
        # only second-level precision under SQLite (no microseconds), so
        # two particles created within the same second could be silently
        # and permanently skipped once the strict '>' comparison moved
        # past that second. Each batch now reads its exact ids, which are
        # always unique.
        prot = self._newEliminationProtocol([5, 6, 7])
        prepared = {}

        def prepareImages(batchItems, batchIndex):
            prepared['ids'] = [item.getObjId() for item in batchItems]
            return _FakePartsSet(batchItems)

        prot.prepareImages = prepareImages
        prot.runJob = lambda *args, **kwargs: None

        with patch(
            "xmipp3.protocols.protocol_eliminate_empty_images.writeSetOfParticles",
        ) as mockWrite:
            prot.eliminationStep(1, [6, 7])

        # 6 and 7 share the same creation second; both must be included.
        self.assertEqual([6, 7], prepared['ids'])
        _, kwargs = mockWrite.call_args
        self.assertNotIn('where', kwargs)
        self.assertEqual('id', kwargs.get('orderBy'))

    def testClassesSpecialBehavoirReturnsPendingCheckWithoutCommitting(self):
        # The classes variant has its own specialBehavoir (it also computes
        # accept/reject decisions via rejectByPopulation). There is no
        # checkpoint any more: it must only decide, never publish or mark
        # the batch as processed - that happens after the elimination job
        # succeeds, from the persisted outputs.
        prot = self.newProtocol(XmippProtEliminateEmptyClasses)
        prot.classesDict = None

        partSet = _FakePartsSet([
            _FakeCreationParticle(5, "2026-09-01 00:00:00"),
            _FakeCreationParticle(6, "2026-09-03 00:00:00"),
        ])

        self.assertIsNone(prot.specialBehavoir(partSet))

        self.assertEqual(set(), prot._getPersistedProcessedIds())
        self.assertFalse(hasattr(prot, 'outputAverages'))
        self.assertTrue(partSet.closed)
        self.assertEqual({5: ACCEPTED, 6: ACCEPTED}, prot.enableCls)

    def testCheckNewOutputCanFinishAfterResumeWithoutInputImages(self):
        from pyworkflow.object import Set

        class PersistedOutput(_FakeSet):
            def enableAppend(self):
                pass

            def setStreamState(self, state):
                self.streamState = state

            def write(self):
                pass

            def copy(self, other, copyId=False):
                pass

        # After Resume no eliminationStep ran in this process, so there is
        # no inputImages; closing the already persisted outputs must not
        # need it.
        prot = self.newProtocol(XmippProtEliminateEmptyParticles)
        _initStreamingState(prot)
        prot.streamClosed = True
        prot.lenPartsSet = 2
        prot.outputParticles = PersistedOutput([1])
        prot.eliminatedParticles = PersistedOutput([2])
        prot._store = lambda *args, **kwargs: None
        self.assertFalse(hasattr(prot, 'inputImages'))

        prot._checkNewOutput()

        self.assertTrue(prot.finished)
        self.assertEqual(2, prot.outputSize)
        self.assertEqual(Set.STREAM_CLOSED, prot.outputParticles.streamState)
        self.assertEqual(Set.STREAM_CLOSED, prot.eliminatedParticles.streamState)


class _FakeRep:
    _samplingRate = 1.5

    def clone(self):
        return _FakeRep()

    def setObjId(self, objId):
        self._objId = objId


class _FakeClassItem:
    def __init__(self, objId, size):
        self._objId = objId
        self._size = size

    def getObjId(self):
        return self._objId

    def getSize(self):
        return self._size

    def getRepresentative(self):
        return _FakeRep()

    def getFirstItem(self):
        return _FakeRep()

    def clone(self):
        return self


class _FakeClassesSet:
    def __init__(self, items, streamClosed=False):
        self._items = {item.getObjId(): item for item in items}
        self._streamClosed = streamClosed
        self.iterCalls = []
        self.closeCalls = 0

    def getFirstItem(self):
        return sorted(self._items.values(), key=lambda i: i.getObjId())[0]

    def iterItems(self, orderBy=None, direction=None, where=None):
        self.iterCalls.append(where)
        ids = sorted(self._items.keys())
        if where:
            threshold = int(where.split('>')[1].strip())
            ids = [i for i in ids if i > threshold]
        for i in ids:
            yield self._items[i]

    def getSize(self):
        return len(self._items)

    def isStreamClosed(self):
        return self._streamClosed

    def close(self):
        self.closeCalls += 1


class _FakeAccumulator:
    def __init__(self):
        self.items = []
        self.streamClosed = False

    def enableAppend(self):
        pass

    def copyAttributes(self, other, attrName):
        pass

    def isStreamClosed(self):
        return self.streamClosed

    def append(self, item):
        self.items.append(item)

    def __len__(self):
        return len(self.items)

    def write(self):
        pass


class TestXmippEliminateEmptyClassesPrepareImagesIncremental(BaseTest):
    """Regression tests for the prepareImages() full-rescan fix in the
    classes/averages variant."""

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)

    def testPrepareImagesOnlyFetchesDeltaNotFullRescan(self):
        # Each eliminationStep now hands prepareImages only its own batch
        # items (read by exact id): prepareImages must not rescan the
        # input, while classesDict still accumulates across batches.
        prot = self.newProtocol(XmippProtEliminateEmptyClasses)
        prot._store = lambda *args, **kwargs: None
        prot._createSetOfAverages = lambda suffix=None: _FakeAccumulator()

        items = [_FakeClassItem(1, 5), _FakeClassItem(2, 7), _FakeClassItem(3, 9)]
        fakeInSet = _FakeClassesSet(items)
        prot.getInput = lambda: fakeInSet

        partsSet1 = prot.prepareImages(items, 1)

        self.assertEqual([], fakeInSet.iterCalls)
        self.assertEqual(3, len(partsSet1))
        self.assertEqual({1: 5, 2: 7, 3: 9}, prot.classesDict)

        # One more class, id 4, has shown up in the input meanwhile and is
        # the whole of the second batch.
        newItem = _FakeClassItem(4, 11)
        fakeInSet2 = _FakeClassesSet(items + [newItem])
        prot.getInput = lambda: fakeInSet2

        partsSet2 = prot.prepareImages([newItem], 2)

        self.assertEqual(
            [],
            fakeInSet2.iterCalls,
            "A later batch must not rescan the whole input again.",
        )
        self.assertEqual(
            1, len(partsSet2),
            "A batch's working set holds only that batch's items.",
        )
        self.assertEqual(4, prot.lenPartsSet)
        self.assertEqual(
            {1: 5, 2: 7, 3: 9, 4: 11},
            prot.classesDict,
            "classesDict must accumulate incrementally too, not be "
            "rebuilt from a full scan every round.",
        )

    def testPrepareImagesOnAveragesInputNeverBuildsClassesDict(self):
        from pwem.objects import SetOfImages

        class _FakeAveragesItem(_FakeClassItem):
            pass

        class _FakeAveragesSet(_FakeClassesSet, SetOfImages):
            def __init__(self, items):
                _FakeClassesSet.__init__(self, items)
                # Set.__del__ reads it; the fake never opens a mapper.
                self._mapper = None

        prot = self.newProtocol(XmippProtEliminateEmptyClasses)
        prot._store = lambda *args, **kwargs: None
        prot._createSetOfAverages = lambda suffix=None: _FakeAccumulator()

        batchItems = [_FakeAveragesItem(1, 0)]
        fakeInSet = _FakeAveragesSet(batchItems)
        prot.getInput = lambda: fakeInSet

        prot.prepareImages(batchItems, 1)

        self.assertIsNone(prot.classesDict)


class TestXmippEliminateEmptyResumeWithoutSteps(BaseTest):
    """A Resume can publish a batch finished before the stop: no elimination
    step has run in that process, so nothing it prepares may be needed."""

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)

    def testANewOutputTakesItsInfoFromTheInput(self):
        prot = self.newProtocol(XmippProtEliminateEmptyParticles)
        inputSet = object()
        prot.getInput = lambda: inputSet
        copied = []

        class NewOutput:
            def copyInfo(self, other):
                copied.append(other)

        newOutput = NewOutput()
        prot._loadOrCreateOutputSet = lambda outputName, SetClass, suffix='': (newOutput, True)

        # It used to copy the info of self.inputImages, which only a step sets
        self.assertFalse(hasattr(prot, 'inputImages'))
        self.assertIs(prot._loadOutputSet(None, 'outputParticles'), newOutput)
        self.assertEqual(copied, [inputSet])

    def testAFinishedBatchGetsBackItsClassesAndTheirPopulationDecision(self):
        prot = self.newProtocol(XmippProtEliminateEmptyClasses, usePopulation=True, minPopulation=50)
        items = [_FakeClassItem(1, 100), _FakeClassItem(2, 100), _FakeClassItem(3, 10)]
        inputSet = _FakeClassesSet(items)
        inputSet.loadAllProperties = lambda: None
        prot.getInput = lambda: inputSet
        prot._loadLogicalSetItemsByIds = lambda inSet, ids: [inSet._items[i] for i in ids]

        prot._ensureBatchClassInfo([1, 2, 3])

        # Without it the batch's classes were never created (no classesDict)
        # and the small class 3 was accepted (no decision)
        self.assertEqual(prot.classesDict, {1: 100, 2: 100, 3: 10})
        self.assertEqual(prot.enableCls, {1: 1, 2: 1, 3: 0})

        # Known already (made by its step in this process): the input is not read again
        prot._loadLogicalSetItemsByIds = lambda inSet, ids: self.fail("read again")
        prot._ensureBatchClassInfo([1, 2, 3])

    def testANewClassesOutputTakesTheRepresentativesSamplingRate(self):
        prot = self.newProtocol(XmippProtEliminateEmptyClasses)
        prot.getInput = lambda: _FakeClassesSet([_FakeClassItem(1, 5)])
        copied = []

        class NewOutput:
            def copyAttributes(self, other, *names):
                copied.append((other._samplingRate, names))

        prot._copyOutputInfo(NewOutput())
        self.assertEqual(copied, [(1.5, ('_samplingRate',))])

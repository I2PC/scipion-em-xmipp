# **************************************************************************
# *
# * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 3 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# **************************************************************************
""" The limits a monitor sends to the CTF consensus and the movie max shift filter while they run. """
import json
import os
import shutil
import tempfile
import unittest

from xmipp3.protocols import XmippProtCTFConsensus, XmippProtMovieMaxShift
from xmipp3.protocols.monitor_limits import MONITOR_LIMITS_FILE, MONITOR_LIMITS_APPLIED_FILE


class MonitorLimitsBase(unittest.TestCase):
    protocolClass = None

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.folder, 'extra'))
        self.prot = self.protocolClass()
        self.prot.setWorkingDir(self.folder)
        self.stored = []
        self.prot._store = lambda *objs: self.stored.append(objs)

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def sendLimits(self, version, limits):
        path = os.path.join(self.folder, 'extra', MONITOR_LIMITS_FILE)
        with open(path, 'w') as f:
            json.dump({'version': version, 'limits': limits, 'requestedBy': 'tester'}, f)
        # A new file on the same second must still be seen as new
        stat = os.stat(path)
        os.utime(path, (stat.st_atime, stat.st_mtime + version))

    def applied(self):
        with open(os.path.join(self.folder, 'extra', MONITOR_LIMITS_APPLIED_FILE)) as f:
            return json.load(f)


class TestCTFConsensusMonitorLimits(MonitorLimitsBase):
    protocolClass = XmippProtCTFConsensus

    def testNothingToTakeWithoutLimits(self):
        self.assertFalse(self.prot._applyMonitorLimits())
        self.assertEqual([], self.stored)
        # But it says that it would take them
        self.assertEqual(0, self.applied()['version'])

    def testTakesTheLimitsAsItsParametersOnce(self):
        self.sendLimits(1, {'minDefocus': 5000, 'maxDefocus': 30000, 'maxAstigmatism': 800, 'maxResolution': 6})
        self.assertTrue(self.prot._applyMonitorLimits())

        self.assertTrue(self.prot.useDefocus.get())
        self.assertEqual((5000, 30000), self.prot._getDefociValues())
        self.assertEqual(800, self.prot._getMaxAstisgmatism())
        self.assertEqual(6, self.prot._getMinResol())
        self.assertEqual([()], self.stored)
        self.assertEqual(1, self.applied()['version'])
        # The same version is not taken again
        self.assertFalse(self.prot._applyMonitorLimits())

    def testNoLimitTurnsTheSelectionOff(self):
        self.sendLimits(1, {'minDefocus': None, 'maxDefocus': None, 'maxAstigmatism': None, 'maxResolution': None})
        self.assertTrue(self.prot._applyMonitorLimits())
        self.assertFalse(self.prot.useDefocus.get())
        self.assertFalse(self.prot.useAstigmatism.get())
        self.assertFalse(self.prot.useResolution.get())

    def testOneSideOfTheDefocusOpen(self):
        self.sendLimits(1, {'minDefocus': None, 'maxDefocus': 30000})
        self.prot._applyMonitorLimits()
        self.assertEqual((0, 30000), self.prot._getDefociValues())

    def testOnlyTheLimitsNamedChange(self):
        resolution = self.prot.resolution.get()
        self.sendLimits(1, {'maxAstigmatism': 900})
        self.prot._applyMonitorLimits()
        self.assertEqual(900, self.prot._getMaxAstisgmatism())
        self.assertEqual(resolution, self.prot.resolution.get())

    def testANewerVersionIsTaken(self):
        self.sendLimits(1, {'maxResolution': 6})
        self.prot._applyMonitorLimits()
        self.sendLimits(2, {'maxResolution': 5})
        self.assertTrue(self.prot._applyMonitorLimits())
        self.assertEqual(5, self.prot._getMinResol())
        self.assertEqual(2, self.applied()['version'])

    def testAVersionAlreadyTakenIsNotTakenAgainAfterAContinue(self):
        self.sendLimits(1, {'maxResolution': 6})
        self.prot._applyMonitorLimits()
        # A Continue: a new process with the parameters it stored, the files still there
        again = self.protocolClass()
        again.setWorkingDir(self.folder)
        again._store = lambda *objs: self.fail('Nothing new to store')
        self.assertFalse(again._applyMonitorLimits())

    def testABrokenFileDoesNotStopTheFilter(self):
        with open(os.path.join(self.folder, 'extra', MONITOR_LIMITS_FILE), 'w') as f:
            f.write('{"version": 1, "limits"')
        self.assertFalse(self.prot._applyMonitorLimits())
        self.assertEqual([], self.stored)

    def testLimitsThatCannotBeStoredAreTriedAgain(self):
        self.sendLimits(1, {'maxResolution': 6})

        def failing(*objs):
            raise RuntimeError('database down')
        self.prot._store = failing
        self.assertFalse(self.prot._applyMonitorLimits())
        self.assertEqual(0, self.applied()['version'])

        self.prot._store = lambda *objs: self.stored.append(objs)
        self.assertTrue(self.prot._applyMonitorLimits())


class TestMovieMaxShiftMonitorLimits(MonitorLimitsBase):
    protocolClass = XmippProtMovieMaxShift

    def testBothLimitsRejectAMoviePastEither(self):
        self.sendLimits(1, {'maxFrameShift': 4, 'maxTotalDrift': 30})
        self.assertTrue(self.prot._applyMonitorLimits())
        self.assertEqual(self.prot.REJ_OR, self.prot.rejType.get())
        self.assertEqual(4, self.prot.maxFrameShift.get())
        self.assertEqual(30, self.prot.maxMovieShift.get())

    def testOnlyTheWholePath(self):
        self.sendLimits(1, {'maxFrameShift': None, 'maxTotalDrift': 30})
        self.prot._applyMonitorLimits()
        self.assertEqual(self.prot.REJ_MOVIE, self.prot.rejType.get())
        self.assertEqual(30, self.prot.maxMovieShift.get())

    def testOnlyTheFrameShift(self):
        self.sendLimits(1, {'maxFrameShift': 4, 'maxTotalDrift': None})
        self.prot._applyMonitorLimits()
        self.assertEqual(self.prot.REJ_FRAME, self.prot.rejType.get())
        self.assertEqual(4, self.prot.maxFrameShift.get())

    def testNoLimitRejectsNothing(self):
        self.sendLimits(1, {'maxFrameShift': None, 'maxTotalDrift': None})
        self.prot._applyMonitorLimits()
        self.assertGreaterEqual(self.prot.maxFrameShift.get(), 1000000)
        self.assertGreaterEqual(self.prot.maxMovieShift.get(), 1000000)

    def testCTFLimitsAreNotItsOwn(self):
        self.sendLimits(1, {'maxResolution': 6})
        self.assertTrue(self.prot._applyMonitorLimits())
        self.assertEqual([], self.stored)

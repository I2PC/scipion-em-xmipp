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
""" New limits for a filter that is already running in streaming.

A monitor (or anybody) writes ``extra/monitor_limits.json`` in the filter's folder::

    {"version": 2, "limits": {"maxResolution": 6.0, ...}, "requestedBy": "...", "requestedAt": "..."}

A limit set to null means "no limit". Only the limits named are changed. On its next round the filter takes
the limits of a version it has not taken yet: it sets them as its own parameters (so its form shows them),
judges with them whatever it judges from then on, and writes ``extra/monitor_limits_applied.json`` with
the version it took. What it judged before keeps its verdict. On its first round it writes that file with
version 0, which tells it takes new limits while it runs.
"""
import json
import logging
import os
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

MONITOR_LIMITS_FILE = 'monitor_limits.json'
MONITOR_LIMITS_APPLIED_FILE = 'monitor_limits_applied.json'


def readJson(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def writeJson(path: str, data: Dict[str, Any]) -> None:
    """ Written whole or not at all: whoever reads it never sees half a file. """
    folder = os.path.dirname(path)
    fd, tmpPath = tempfile.mkstemp(dir=folder, prefix='.' + os.path.basename(path), suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(data, f, indent=2)
        os.replace(tmpPath, path)
    except BaseException:
        if os.path.exists(tmpPath):
            os.remove(tmpPath)
        raise


def limitValue(limits: Dict[str, Any], key: str) -> Optional[float]:
    """ The limit as a positive number, or None for no limit. """
    value = limits.get(key)
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


class MonitorLimitsMixin:
    """ For a streaming filter: takes the limits a monitor leaves in its folder while it runs.

    The filter calls ``_applyMonitorLimits`` on each round of its steps generator and implements
    ``_setMonitorLimits``, which sets its parameters from the limits and returns the ones it changed.
    """

    def _setMonitorLimits(self, limits: Dict[str, Any]) -> List:
        raise NotImplementedError

    def _appliedMonitorLimitsVersion(self) -> int:
        applied = readJson(self._getExtraPath(MONITOR_LIMITS_APPLIED_FILE)) or {}
        try:
            return int(applied.get('version') or 0)
        except (TypeError, ValueError):
            return 0

    def _applyMonitorLimits(self) -> bool:
        """ Take the limits of a version not taken yet. True if it took them. """
        if not getattr(self, '_monitorLimitsAnnounced', False):
            # Says that this run takes new limits while it runs (one started with older code does not)
            appliedPath = self._getExtraPath(MONITOR_LIMITS_APPLIED_FILE)
            if not os.path.exists(appliedPath):
                try:
                    writeJson(appliedPath, {'version': 0})
                except OSError as e:
                    logger.warning('Cannot write %s: %s', appliedPath, e)
            self._monitorLimitsAnnounced = True
        path = self._getExtraPath(MONITOR_LIMITS_FILE)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return False
        if mtime == getattr(self, '_monitorLimitsMtime', None):
            return False
        self._monitorLimitsMtime = mtime

        data = readJson(path)
        if data is None:
            logger.warning('The monitor limits in %s cannot be read; they are ignored.', path)
            return False
        try:
            version = int(data.get('version') or 0)
        except (TypeError, ValueError):
            version = 0
        if version <= self._appliedMonitorLimitsVersion():
            return False
        limits = data.get('limits')
        if not isinstance(limits, dict):
            limits = {}

        try:
            changed = self._setMonitorLimits(limits)
            if changed:
                # The whole protocol, as the filter stores itself on its rounds: its form shows them
                self._store()
            writeJson(self._getExtraPath(MONITOR_LIMITS_APPLIED_FILE),
                      {'version': version, 'appliedAt': datetime.now().isoformat(timespec='seconds'),
                       'limits': limits})
        except Exception as e:
            # The filter goes on with the limits it had, and tries again on its next round
            self._monitorLimitsMtime = None
            self.error('The new limits from the monitor could not be taken (%s); the previous ones stay.' % e)
            return False
        self.info('New limits from the monitor (version %d, asked by %s): %s. They judge what comes from '
                  'now on; what was judged before keeps its verdict.'
                  % (version, data.get('requestedBy') or 'unknown', json.dumps(limits, sort_keys=True)))
        return True

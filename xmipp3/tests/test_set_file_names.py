"""Protocols do not ask an input Set for its file name unless a program really reads that file: asking for it
makes some storages write a whole copy of the Set."""
import unittest
from unittest.mock import MagicMock

from xmipp3.protocols.protocol_particle_pick import XmippProtParticlePicking
from xmipp3.protocols.protocol_preprocess.protocol_preprocess import XmippProtPreprocessParticles
from xmipp3.protocols.protocol_screen_deepConsensus import XmippProtScreenDeepConsensus


def _setWithoutFileName(**values):
    inputSet = MagicMock()
    inputSet.getFileName.side_effect = AssertionError("The Set was asked for its file")
    for name, value in values.items():
        getattr(inputSet, name).return_value = value
    return inputSet


class TestSetFileNames(unittest.TestCase):

    def test_ThePreprocessSummaryNamesItsInputParticles(self):
        protocol = XmippProtPreprocessParticles()
        particles = _setWithoutFileName(getNameId="outputParticles.12", getSize=300)
        protocol.inputParticles = MagicMock(get=MagicMock(return_value=particles))

        self.assertEqual(protocol._summary()[0], "Input particles: outputParticles.12 (300)")

    def test_ThePickerAsksForTheFileOnlyToOpenThePickingWindow(self):
        protocol = XmippProtParticlePicking()
        micrographs = _setWithoutFileName()
        protocol.inputMicrographs = MagicMock(get=MagicMock(return_value=micrographs))
        protocol.importFolder.set("/data/picked")
        protocol._insertFunctionStep = MagicMock()

        protocol._insertAllSteps()

        micrographs.getFileName.assert_not_called()

    def test_DeepConsensusRecordsItsInputsByName(self):
        ctffind = MagicMock()
        ctffind.getRunName.return_value = "ctffind"
        pointer = MagicMock()
        pointer.getObjValue.return_value = ctffind
        pointer.getExtended.return_value = "outputCTF"
        self.assertEqual(XmippProtScreenDeepConsensus._inputName(pointer), "ctffind (outputCTF)")

        # A pointer straight to an object, not to a protocol's output
        direct = MagicMock()
        direct.getObjValue.return_value = _setWithoutFileName()
        direct.getExtended.return_value = None
        direct.get.return_value = _setWithoutFileName(getNameId="outputCoordinates.7")
        self.assertEqual(XmippProtScreenDeepConsensus._inputName(direct), "outputCoordinates.7")


if __name__ == "__main__":
    unittest.main()

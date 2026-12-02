"""Critical deployment contracts; numerical fixtures are not research evidence."""
import json
import tempfile
import unittest
from pathlib import Path
from nutrivision.torch_inference import model_service, TorchModelService
from research.fresh_benchmark.export import export


class DeploymentContractTests(unittest.TestCase):
    def test_missing_deployment_falls_back_to_historical(self):
        from nutrivision.inference import ModelService
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsInstance(model_service(tmp),ModelService)
            (Path(tmp)/'deployment.json').write_text('{}')
            self.assertIsInstance(model_service(tmp),TorchModelService)
            with self.assertRaises(ValueError):model_service(tmp,'override.json')

    def test_pilot_cannot_be_exported_as_selected_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'protocol.json').write_text(json.dumps(dict(args=dict(pilot_per_class=10))))
            with self.assertRaises(ValueError):export(root,root/'deployment')
            self.assertFalse((root/'deployment').exists())


if __name__=='__main__':unittest.main()

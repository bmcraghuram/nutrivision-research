"""Software contracts only; these fixtures are not experimental evidence."""
import unittest
import numpy as np
from research.phase3.acquire_external import DuplicateIndex,metadata_eligibility


class ExternalContracts(unittest.TestCase):
    def page(self):
        fields=dict(LicenseShortName='CC BY 4.0',Credit='Own work',DateTimeOriginal='2025-06-01',Artist='Photographer',LicenseUrl='https://creativecommons.org/licenses/by/4.0/')
        return dict(pageid=1,title='File:Actual photo.jpg',imageinfo=[dict(extmetadata={k:dict(value=v) for k,v in fields.items()},metadata=[dict(name='DateTimeOriginal',value='2025:06:01 12:00:00')],mime='image/jpeg',descriptionurl='https://commons.wikimedia.org/wiki/File:Actual_photo.jpg',url='https://upload.wikimedia.org/photo.jpg')])
    def test_license_capture_and_camera_checks(self):
        p=self.page();self.assertEqual(metadata_eligibility(p,['CC BY 4.0'])['capture_evidence'],'matching_camera_and_page_year')
        for key,value in [('Credit','Downloaded elsewhere'),('LicenseShortName','All rights reserved'),('DateTimeOriginal','2023-01-01'),('DateTimeOriginal','2026-02-31')]:
            p=self.page();p['imageinfo'][0]['extmetadata'][key]['value']=value
            with self.assertRaises(ValueError):metadata_eligibility(p,['CC BY 4.0'])
        p=self.page();p['imageinfo'][0]['metadata'][0]['value']='2014:01:01'
        with self.assertRaises(ValueError):metadata_eligibility(p,['CC BY 4.0'])
    def test_duplicate_banding_catches_four_bit_change_across_bands(self):
        index=DuplicateIndex([dict(sha256='a',pixel_sha256='b',dhash='0')])
        self.assertTrue(index.duplicate(dict(sha256='x',pixel_sha256='y',dhash=str(sum(1<<(13*j) for j in range(4))))))
        self.assertFalse(index.duplicate(dict(sha256='x',pixel_sha256='y',dhash=str(2**64-1))))


class PeftContracts(unittest.TestCase):
    def test_lora_identity_and_gradient_flow_keep_base_frozen(self):
        import torch
        from research.phase3.peft import LoRALinear
        torch.manual_seed(9);base=torch.nn.Linear(6,18);layer=LoRALinear(base,rank=2,alpha=4);x=torch.randn(4,6)
        torch.testing.assert_close(layer(x),base(x),rtol=0,atol=0)
        layer(x).square().sum().backward();self.assertGreater(float(layer.lora_b.grad.norm()),0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in base.parameters()))
        self.assertEqual(float(layer.lora_a.grad.norm()),0.)
    def test_adapter_identity_and_zero_initialized_up_projection(self):
        import torch
        from research.phase3.peft import ResidualAdapter
        base=torch.nn.Linear(6,6);layer=ResidualAdapter(base,dimension=6,rank=2);x=torch.randn(4,6)
        torch.testing.assert_close(layer(x),base(x),rtol=0,atol=0)
        layer(x).square().sum().backward();self.assertGreater(float(layer.adapter_up.weight.grad.norm()),0)
        self.assertTrue(all(p.grad is None for p in base.parameters()))


if __name__=='__main__':unittest.main()

"""Regression checks for shared split IDs, image geometry, visibility and checkpoint schemas."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch

from src.config import PROJECT_ROOT
from src.data.dataset import PARTS, FLIP_PARTS, crop_geometry, resolve_test
from src.data.split import load_splits, split_ids
from src.classical.features import encode_view, to_original, TTA_VIEWS, SIZE as CLASSICAL_SIZE
from src.classical.models import VisibleKNN
from src.cnn.models import build_model
from src.cnn.predict import load_checkpoint, decode
from src.cnn.train import heatmap_loss
from src.evaluation.scorer import score_rows


class GeometryTests(unittest.TestCase):
    def test_crop_inverse(self):
        row = SimpleNamespace(width=256, height=171, box_x=46.1, box_y=58.4, box_w=190, box_h=89.1)
        points = np.array([[56.3,90.1],[126.5,113.1]],dtype=np.float32)
        for use_box in (True,False):
            scale, offset = crop_geometry(row, use_box=use_box)
            np.testing.assert_allclose(((points*scale+offset)-offset)/scale, points, atol=2e-5)

    def test_tta_restores_anatomical_sides(self):
        image = np.zeros((CLASSICAL_SIZE,CLASSICAL_SIZE,3), dtype=np.uint8)
        original = np.arange(30,dtype=np.float32).reshape(15,2) + 30
        views = [encode_view(image, np.eye(3), zoom, flip) for zoom,flip in TTA_VIEWS]
        matrices = np.stack([view[1] for view in views])[None]
        transformed=[]
        for _, matrix, flip in views:
            points=original@matrix[:,:2].T+matrix[:,2]
            if flip:
                points=points[list(FLIP_PARTS)]
            transformed.append(points/(CLASSICAL_SIZE-1))
        recovered=to_original(np.array(transformed)[None],matrices)
        np.testing.assert_allclose(recovered, np.broadcast_to(original,recovered.shape),atol=2e-5)
        self.assertEqual(tuple(FLIP_PARTS[i] for i in FLIP_PARTS), tuple(range(15)))

    def test_nested_private_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            folder=base/"private_test"/"private_test"
            folder.mkdir(parents=True)
            (folder/"bird.jpg").touch()
            pd.DataFrame([dict(id="bird",width=100,height=80,box_x=0,box_y=0,box_w=90,box_h=70)]).to_csv(
                base/"private_test"/"private_test.csv",index=False)
            rows, resolved=resolve_test(base,"private_test")
            self.assertEqual(rows.id.tolist(),["bird"])
            self.assertEqual(resolved,folder)


class EvaluationTests(unittest.TestCase):
    def test_pck_boundary_mask_and_missing(self):
        truth={"a":(0.,0.,1,100.),"b":(5.,5.,0,100.),"c":(0.,0.,1,100.)}
        self.assertEqual(score_rows(truth,{"a":(3.,4.)}),0.5)
        self.assertEqual(score_rows(truth,{"a":(3.,4.01),"c":(None,None)}),0.)

    def test_invisible_loss_is_masked(self):
        logits=torch.randn(1,15,40,40)
        xy=torch.zeros(1,15,2)
        visible=torch.zeros(1,15,dtype=torch.bool)
        visible[:,0]=True
        first=heatmap_loss(logits,xy,visible)
        xy[:,1:]=100
        torch.testing.assert_close(first,heatmap_loss(logits,xy,visible))
        self.assertEqual(heatmap_loss(logits,xy,torch.zeros_like(visible)).item(),0)

    def test_heatmap_pixel_units(self):
        heatmap=torch.zeros(1,15,40,40)
        heatmap[:,:,12,20]=1
        result=decode(heatmap)
        torch.testing.assert_close(result,torch.tensor([80.,48.]).expand_as(result))

    def test_knn_small_training_set(self):
        x=np.array([[0.,0.],[1.,1.]],dtype=np.float32)
        y=np.array([[[10.,20.]],[[30.,40.]]],dtype=np.float32)
        model=VisibleKNN(x,y,np.ones((2,1),dtype=bool),jobs=1)
        np.testing.assert_allclose(model.predict(x),y,atol=1e-4)


class SplitAndCheckpointTests(unittest.TestCase):
    def test_manifest_matches_original_seed(self):
        rows=pd.DataFrame({"id":[f"c{i:05d}" for i in range(3001,11789)]})
        expected=split_ids(rows)
        actual=load_splits(rows,PROJECT_ROOT/"data/splits")
        self.assertEqual([len(actual[key]) for key in actual],[7032,878,878])
        for key in actual:
            self.assertEqual(actual[key].id.tolist(),expected[key])

    def test_checkpoint_schema_and_legacy_weights(self):
        model=build_model("resnet18_regression")
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"old.pt"
            saved={"config":{"name":"resnet18_regression","size":160},"model":model.state_dict()}
            torch.save(saved,path)
            loaded,_=load_checkpoint(path,torch.device("cpu"),"resnet18_regression")
            torch.testing.assert_close(loaded.fc.weight,model.fc.weight)
            with self.assertRaises(ValueError):
                load_checkpoint(path,torch.device("cpu"),"resnet18_heatmap")
            saved["parts"]=list(reversed(PARTS))
            torch.save(saved,path)
            with self.assertRaises(ValueError):
                load_checkpoint(path,torch.device("cpu"))

    def test_model_allowlist(self):
        with self.assertRaises(ValueError):
            build_model("unsupported_architecture")


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()

import tempfile
from pathlib import Path
import unittest
from research.common import (CLASSES,write_json,digest,format_labels,parse_labels,
                              reviewed_samples,summarize_predictions,review_progress)
from tools.prepare_dataset import prepare


class DatasetTests(unittest.TestCase):
    def test_exclusion_is_saved_without_becoming_negative_ground_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=self.make_session(root,'s1','train')
            write_json(folder/'reviews.json',{})
            image=folder/'images/000.jpg'
            write_json(folder/'excluded.json',{'000.jpg':{'image_sha256':digest(image),'reason':'unusable'}})
            progress=review_progress(folder)
            self.assertEqual(progress['excluded'],['000.jpg'])
            self.assertEqual(progress['pending'],[])
            with self.assertRaisesRegex(ValueError,'No human-reviewed'): reviewed_samples(root)
            image.write_bytes(b'changed image')
            self.assertEqual(review_progress(folder)['pending'],['000.jpg'])

    def test_export_requires_explicit_decision_for_every_captured_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'raw';folder=self.make_session(root,'s1','train')
            (folder/'images/001.jpg').write_bytes(b'not reviewed')
            with self.assertRaisesRegex(ValueError,'Complete review/exclusion'):
                prepare(root,Path(tmp)/'export')
    def make_session(self,root,name,split,content=None):
        folder=root/name
        (folder/"images").mkdir(parents=True); (folder/"labels").mkdir()
        write_json(folder/"metadata.json",{"person":"p01","split":split,"condition":"normal"})
        image=folder/"images/000.jpg"; label=folder/"labels/000.txt"
        image.write_bytes(content or name.encode())  # Byte fixtures; not real captured data.
        boxes=[{"cls":i,"xyxy":[.1,.1,.3,.4]} for i in range(4)]
        label.write_text(format_labels(boxes),encoding="utf-8")
        write_json(folder/"reviews.json",{"000.jpg":{"image_sha256":digest(image),
            "label_sha256":digest(label),"negative":False}})
        return folder

    def test_unreviewed_proposals_cannot_enter_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=self.make_session(root,"s1","train")
            (folder/"reviews.json").unlink()
            with self.assertRaisesRegex(ValueError,"No human-reviewed"): reviewed_samples(root)

    def test_modified_labels_invalidate_human_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); folder=self.make_session(root,"s1","train")
            (folder/"labels/000.txt").write_text("",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"changed after review"): reviewed_samples(root)

    def test_exact_image_duplicate_cannot_cross_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.make_session(root,"s1","train",b"duplicate")
            self.make_session(root,"s2","test",b"duplicate")
            with self.assertRaisesRegex(ValueError,"duplicate across splits"): reviewed_samples(root)

    def test_export_preserves_sessions_and_counts_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"raw"
            for name,split in (("s1","train"),("s2","val"),("s3","test")): self.make_session(root,name,split)
            out=Path(tmp)/"export"
            stats=prepare(root,out)
            self.assertEqual(stats["test"]["sessions"],["s3"])
            self.assertTrue((out/"images/test/s3__000.jpg").exists())
            self.assertFalse((out/"images/train/s3__000.jpg").exists())
            with self.assertRaisesRegex(ValueError,"already exists"): prepare(root,out)

    def test_missing_class_fails_before_export_directory_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"raw"
            self.make_session(root,"s1","train")
            output=Path(tmp)/"export"
            with self.assertRaisesRegex(ValueError,"Each split"): prepare(root,output)
            self.assertFalse(output.exists())

    def test_normalized_box_must_stay_inside_image(self):
        with self.assertRaises(ValueError): parse_labels("0 0.1 0.1 0.5 0.5\n")
        with self.assertRaises(ValueError): parse_labels("4 0.5 0.5 0.1 0.1\n")
        with self.assertRaises(ValueError): parse_labels("0 nan 0.5 0.1 0.1\n")


class MetricTests(unittest.TestCase):
    def test_wrong_class_counts_as_false_positive_and_false_negative(self):
        samples=[{"name":"image.jpg","boxes":[{"cls":0,"xyxy":[.1,.1,.5,.5]}]}]
        preds={"image.jpg":{"boxes":[{"cls":1,"xyxy":[.1,.1,.5,.5],"conf":.9}]}}
        result=summarize_predictions(samples,preds)
        self.assertEqual(result["micro"]["tp"],0)
        self.assertEqual(result["micro"]["fp"],1)
        self.assertEqual(result["micro"]["fn"],1)
        self.assertEqual(result["confusion_true_rows_pred_columns"][0][1],1)

    def test_duplicate_prediction_is_not_a_second_true_positive(self):
        box={"cls":0,"xyxy":[.1,.1,.5,.5],"conf":.9}
        samples=[{"name":"image.jpg","boxes":[box]}]
        result=summarize_predictions(samples,{"image.jpg":{"boxes":[box,box]}})
        self.assertEqual(result["micro"]["tp"],1)
        self.assertEqual(result["micro"]["fp"],1)

    def test_false_activation_on_background_is_counted(self):
        box={"cls":2,"xyxy":[.1,.1,.5,.5],"conf":.9}
        result=summarize_predictions([{"name":"empty.jpg","boxes":[]}],{"empty.jpg":{"boxes":[box]}})
        self.assertEqual(result["micro"]["fp"],1)
        self.assertEqual(result["confusion_true_rows_pred_columns"][-1][2],1)


if __name__=="__main__": unittest.main()

import json, tempfile, unittest
from pathlib import Path
import yaml
from summarize_ms2_head_pilot import summarize

class SummaryTests(unittest.TestCase):
    def fixture(self, bad=None):
        d = Path(tempfile.mkdtemp()); (d/'pilot_plan.json').write_text('{}')
        for arm, layers, cosine in [('baseline',(1,1),.8),('ctx0',(0,1),.799)]:
            a=d/arm; (a/'model/epoch_001').mkdir(parents=True)
            (a/'train.log').write_text('PILOT_PASS arm='+arm+'\n')
            cfg={'foundation': {'train_data':'train.tsv','batch_size':8,'property_batch_size':16,'epochs':1,'max_train_batches_per_epoch':4,'max_validation_batches':3,'seed':1,'init_seed':1,'inverse_evaluation_records':256,'inverse_weight':0.5,'model':{'inverse':{'model_dim':320,'decoder_layers':2}}}}
            (a/'foundation_train.json').write_text(json.dumps(cfg))
            (a/'model/epoch_001/model.safetensors').write_bytes(b'x'*10)
            (a/'model/epoch_001/metadata.yaml').write_text(yaml.safe_dump({'ms2_context_layers':layers[0],'ms2_fragment_layers':layers[1],'target_normalization':{'mean':1}}))
            value = 'nan' if bad == 'nan' else cosine
            (a/'model/validation_metrics.tsv').write_text('ms2_cosine_similarity\tms2_spectrum_count\n%s\t256\n' % value)
        return d
    def test_pass_and_accuracy_failure_report(self):
        d=self.fixture(); out=d/'report.json'; report=summarize(d,out); self.assertTrue(report['gate']['pass']); self.assertEqual(report['arms']['baseline']['validation']['records'],256)
        d=self.fixture(); (d/'ctx0/model/validation_metrics.tsv').write_text('ms2_cosine_similarity\tms2_spectrum_count\n0.7\t256\n'); out=d/'r.json'; self.assertFalse(summarize(d,out)['gate']['pass'])
    def test_missing_checkpoint_nan_and_mismatch_reject(self):
        d=self.fixture(); (d/'ctx0/model/epoch_001/model.safetensors').unlink()
        with self.assertRaises(ValueError): summarize(d,d/'r')
        d=self.fixture('nan')
        with self.assertRaises(ValueError): summarize(d,d/'r')
        d=self.fixture(); (d/'ctx0/model/validation_metrics.tsv').write_text('ms2_cosine_similarity\tms2_spectrum_count\n.7\t64\n')
        with self.assertRaises(ValueError): summarize(d,d/'r')

    def test_missing_normalization_and_inverse_mismatch_reject(self):
        d=self.fixture(); (d/'ctx0/model/epoch_001/metadata.yaml').write_text(yaml.safe_dump({'ms2_context_layers':0,'ms2_fragment_layers':1}))
        with self.assertRaisesRegex(ValueError, 'target normalization'):
            summarize(d,d/'r')
        d=self.fixture(); cfg=json.loads((d/'ctx0/foundation_train.json').read_text()); cfg['foundation']['model']['inverse']['model_dim']=321; (d/'ctx0/foundation_train.json').write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, 'inverse model'):
            summarize(d,d/'r')

if __name__ == '__main__': unittest.main()

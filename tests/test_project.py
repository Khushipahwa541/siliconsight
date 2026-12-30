import json, unittest
from pathlib import Path
from src.inference import load_bundle,predict
from src.schema import DEFAULTS
ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bundle=load_bundle()
    def test_probabilities(self):
        for row in [DEFAULTS]+[s['values'] for s in self.bundle['samples']]:
            result=predict(row,self.bundle)
            self.assertGreaterEqual(result['risk_score'],0)
            self.assertLessEqual(result['risk_score'],1)
            self.assertEqual(result['flagged'],result['risk_score']>=result['threshold'])
    def test_clock_example(self):
        self.assertGreater(predict({**DEFAULTS,'clock_ns':20},self.bundle)['risk_score'],
                           predict({**DEFAULTS,'clock_ns':55},self.bundle)['risk_score'])
    def test_input_validation(self):
        for row in [{**DEFAULTS,'logic_depth':100},{**DEFAULTS,'corner':.5},
                    {**DEFAULTS,'wire_mm':float('nan')},{**DEFAULTS,'foo':1},{**DEFAULTS,'clock_ns':True}]:
            with self.assertRaises(ValueError): predict(row,self.bundle)
        with self.assertRaises(ValueError): predict({},self.bundle)
    def test_group_disjoint(self):
        split=json.loads((ROOT/'artifacts'/'split_manifest.json').read_text())
        groups=[set(split[k]) for k in ['train','validation','test']]
        self.assertFalse(groups[0]&groups[1] or groups[1]&groups[2] or groups[0]&groups[2])
        self.assertEqual(len(set.union(*groups)),144)
    def test_heldout_improvement(self):
        stats=self.bundle['metrics']['test']
        self.assertGreater(stats['Gradient boosting']['pr_auc'],stats['Prevalence baseline']['pr_auc'])
        self.assertGreater(self.bundle['metrics']['regression']['mean_baseline_mae_ns'],self.bundle['metrics']['regression']['mae_ns'])
if __name__=='__main__': unittest.main()

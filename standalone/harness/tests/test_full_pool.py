import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from full_pool import partition,tournament

class FullPoolTests(unittest.TestCase):
    def test_all_tools_enter_balanced_first_round(self):
        names=[f't{i:04d}' for i in range(2024)]
        groups=partition(names)
        self.assertEqual([n for group in groups for n in group],names)
        self.assertEqual(len(groups),127)
        self.assertLessEqual(max(map(len,groups)),16)
        self.assertGreaterEqual(min(map(len,groups)),15)

    def test_tournament_uses_local_winners_and_preserves_coverage(self):
        pool={f't{i:04d}':{'description':'public'} for i in range(2024)}
        observed=[]
        def predict(body,round_index,offset):
            self.assertLessEqual(len(body['questions']),16)
            answers={}
            for key,q in body['questions'].items():
                keys=list(q['criteria'])
                if round_index==0:observed.extend(v.split(': ')[0] for v in q['criteria'].values())
                answers[key]={'choice':keys[0],'probabilities':{k:float(k==keys[0]) for k in keys}}
            return {'answers':answers}
        result=tournament({'query':'query'},pool,predict)
        self.assertEqual(observed,sorted(pool))
        self.assertEqual([r['input_count'] for r in result['rounds']],[2024,127,8])
        self.assertEqual(result['selected'],'t0000')
        self.assertEqual(len(result['finalists_ranking']),8)

if __name__=='__main__':unittest.main()

"""Standard-library-only boundary/alignment checks for B's supplied counting rule."""
import sys,unittest
from pathlib import Path
from datetime import date
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stocknet_rule import gen


class StockNetRuleTests(unittest.TestCase):
    def run_rule(self,m=.01,news=None,prices=None,splits=None):
        prices=prices or [(date(2021,1,d),m if d==11 else .01) for d in (4,5,6,7,8,11)]
        news={date(2021,1,d) for d in (6,7,10)} if news is None else news
        return gen({'A':prices},{'A':news},splits or [('val',date(2021,1,11),date(2021,1,12))])

    def test_exact_neutral_interval_boundaries(self):
        self.assertEqual(self.run_rule(-.005),[])
        self.assertEqual(self.run_rule(.0054999),[])
        self.assertEqual(self.run_rule(.0055)[0][-1],1)
        self.assertEqual(self.run_rule(-.0050001)[0][-1],0)

    def test_weekend_news_maps_to_next_trading_prediction(self):
        self.assertEqual(len(self.run_rule()),1)
        self.assertEqual(len(self.run_rule(news={date(2021,1,d) for d in (6,7,8)})),1)

    def test_target_day_news_cannot_fill_target_corpus(self):
        self.assertEqual(self.run_rule(news={date(2021,1,d) for d in (6,7,11)}),[])

    def test_each_prediction_corpus_requires_news(self):
        self.assertEqual(self.run_rule(news={date(2021,1,d) for d in (6,10)}),[])

    def test_prior_price_before_calendar_window_is_required(self):
        self.assertEqual(self.run_rule(prices=[(date(2021,1,d),.01) for d in (7,8,11)]),[])

    def test_split_is_left_closed_right_open_on_target_date(self):
        self.assertEqual(self.run_rule(splits=[('train',date(2021,1,4),date(2021,1,11))]),[])
        self.assertEqual(self.run_rule()[0][2],'val')


if __name__=='__main__':unittest.main(verbosity=2)

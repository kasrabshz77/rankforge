from submission.imports2 import *
from submission.features import get_features as basic_features
from submission.bm25f_score import BM25FScorer
from submission.smallest_window_score import SmallestWindowScorer
from submission.params_window import params_window


class BestModel:

    def __init__(self):
        self.model = None
        self.columns = list(range(15))
        self.rounds = 25

        self.params = {
            "booster": "gbtree",
            "objective": "rank:pairwise",
            "eval_metric": "ndcg",
            "eta": 0.1,
            "max_depth": 3,
            "gamma": 0.0,
            "subsample": 0.8,
            "seed": 42
        }

    def extract_features(self, signal_file, idf, avg_length=None):

        query_dict = load_train_data(signal_file)

        basic = basic_features(signal_file, idf)

        scorer = SmallestWindowScorer(
            idf,
            query_dict,
            dict(params_window, pagerank_lambda=0.0)
        )

        if avg_length is not None:
            scorer.avg_length = dict(avg_length)

        extra = []
        groups = []
        pairs = []

        for q, docs in query_dict.items():

            groups.append(len(docs))
            required = set(q.query_words)
            query_length = max(len(required), 1)

            for url, doc in docs.items():

                pairs.append((str(q), url))

                bm25 = BM25FScorer.get_sim_score(
                    scorer, q, doc
                )

                window = scorer.get_smallest_window(q, doc)

                proximity = (
                    len(required) / window
                    if math.isfinite(window) and window > 0
                    else 0.0
                )

                pagerank = math.log1p(doc.pagerank)

                raw = scorer.get_doc_vector(
                    q, doc,
                    {"tf": "n", "df": "n", "norm": None}
                )

                coverage = [
                    sum(
                        raw[field].get(term, 0) > 0
                        for term in required
                    ) / query_length
                    for field in scorer.TFTYPES
                ]

                extra.append([
                    bm25,
                    proximity,
                    pagerank,
                    *coverage,
                    math.log1p(doc.body_length),
                    math.log1p(len(doc.url))
                ])

        X = np.column_stack([
            basic,
            np.asarray(extra, dtype=float)
        ])

        return X, groups, pairs, dict(scorer.avg_length)


    def train_and_predict(
        self, train_signal_file, train_rel_file,
        test_signal_file, idf
    ):

        X_train, train_groups, pairs, averages = (
            self.extract_features(train_signal_file, idf)
        )

        X_test, test_groups, _, _ = self.extract_features(
            test_signal_file, idf, averages
        )

        evaluator = NDCG()
        evaluator.get_rel_scores(train_rel_file)

        y_train = np.asarray([
            evaluator.rel_scores[q][url]
            for q, url in pairs
        ])

        dtrain = xgb.DMatrix(
            X_train[:, self.columns],
            label=np.clip(np.rint(y_train), 0, 3)
        )

        dtrain.set_group(train_groups)

        dtest = xgb.DMatrix(
            X_test[:, self.columns]
        )

        dtest.set_group(test_groups)

        self.model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=self.rounds,
            verbose_eval=False
        )

        return self.model.predict(dtest)

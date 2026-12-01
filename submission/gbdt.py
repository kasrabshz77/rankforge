from submission.imports2 import *

class GBDTLearner:

    def __init__(self):
        self.params = None
        self.model = None

    def train_model (self, dtrain, evallist):

        '''
        - Specifies parameters for XGBoost training
        - Trains model

        Args:
                dtrain (type DMatrix): DMatrix is a internal data structure that used by XGBoost 
                which is optimized for both memory efficiency and training speed.

                evallist (array of tuples): The datasets on which the algorithm reports performance as training takes place


        Returns: none
        '''
        num_rounds = 67 #Experiment with different values of this parameter

        ### Begin your code
        self.params = {
            "booster": "gbtree",
            "objective": "rank:pairwise",
            "eval_metric": "ndcg",
            "eta": 0.1,
            "gamma": 0.0,
            "max_depth": 2,
            "subsample": 1.0,
            "seed": 42
        }

        self.model = xgb.train(
            self.params,
            dtrain,
            num_boost_round=num_rounds,
            evals=evallist
        )

        ### End your code

    def predict_model (self, dtest):

        '''
        - Output predicted scores based on the trained model.

        Args:
                dtest (type DMatrix): DMatrix that contains the dev/test signal data

        Returns:
                y_pred (numpy array of dimension (N,)): Predicted relevance scores for each query, document pair
                based on the trained  model.
        '''
        ### Begin your code
        return self.model.predict(dtest)

        ### End your code



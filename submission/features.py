from submission.imports2 import *
from submission.ascore import AScorer

WEIGHTING = 'lnnlnc'
def get_features (signal_file, idf):
    '''
    Create a feature vector from the signal file and from the idf_dict. 

    Args:
        signal_file: filepath to signal file
        idf: object of class Idf (with idf built)

    Returns:
        feature_vec (numpy array of dimension (N, 5)): N is the number of (query, document)
        pairs in the relevance file.
    '''

    # Experiment with different values of weighting below. Note that this uses dddqqq notation.
    # Make sure to set weighting to the best value prior to submitting your code.
    # You should be able to support lnn.ltc weighting, along with any other weighting that you experiment with




    assert len(WEIGHTING) == 6, "Invalid weighting scheme."        

    feature_vec = []

    ### Begin your code
    doc_scheme = {
        "tf": WEIGHTING[0],
        "df": WEIGHTING[1],
        "norm": None
    }

    query_scheme = {
        "tf": WEIGHTING[3],
        "df": WEIGHTING[4],
        "norm": WEIGHTING[5]
    }

    scorer = AScorer(
        idf,
        query_weight_scheme=query_scheme,
        doc_weight_scheme=doc_scheme
    )

    query_dict = load_train_data(signal_file)

    for q, documents in query_dict.items():

        query_vec = scorer.get_query_vector(q)

        for doc in documents.values():

            doc_vec = scorer.get_doc_vector(q, doc)

            features = [
                sum(
                    weight * doc_vec[field].get(term, 0)
                    for term, weight in query_vec.items()
                )
                for field in scorer.TFTYPES
            ]

            feature_vec.append(features)

    feature_vec = np.asarray(feature_vec, dtype=float)

    ### End your code

    return feature_vec


def get_relevance (relevance_file):
    '''
    Extract relevance scores from the relevance file. This should be a simple wrapper (<10 lines) over
    the get_rel_scores() function in the NDCG class.

    Args:
        relevance_file: filepath to relevance file

    Returns:
        relevance_vec (numpy array of dimension (N,)): N is the number of (query, document)
        pairs in the relevance file.   
        ndcg_obj: NDCG object which contains relevance scores
    '''  


    relevance_vec = []
    ndcg_obj = NDCG()

    ### Begin your code
    ndcg_obj.get_rel_scores(relevance_file)

    for query, url_scores in ndcg_obj.rel_scores.items():
        for url, relevance in url_scores.items():
            relevance_vec.append(relevance)

    relevance_vec = np.asarray(relevance_vec, dtype=float)

    ### End your code

    return relevance_vec, ndcg_obj







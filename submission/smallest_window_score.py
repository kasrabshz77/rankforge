from submission.cosine_score import * #modified
from submission.bm25f_score import * #modified
class SmallestWindowScorer(BM25FScorer): 
    """
     A skeleton for implementing the Smallest Window scorer in Task 3.
     Note: The class provided in the skeleton code extends BM25Scorer in Task 2. 
     However, you don't necessarily have to use Task 2. (You could also use Task 1, 
     in which case, you'd probably like to extend CosineSimilarityScorer instead.)
     Also, feel free to modify or add helpers inside this class.

     Note: If you plan to use cosine similarity scorer
             - change parent class to CosineSimilarityScorer 
             - change normalization method in get_sim_score 
    """
    def __init__(self, idf, query_dict, params, query_weight_scheme=None, doc_weight_scheme=None): #modified
        super().__init__(idf, query_dict, params, query_weight_scheme=query_weight_scheme, doc_weight_scheme=doc_weight_scheme) #modified
        self.query_dict = query_dict

        # smallest window specific weights
        self.B = params["B"]
        self.window_power = params.get("window_power", 1.0)

    # Write helper functions here
    ### Begin your code
    def smallest_span(self, hits, required):
        if not required or not hits:
            return float("inf")

        hits = sorted(hits)
        counts = {}
        covered = 0
        left = 0
        best = float("inf")

        for right, (position, term) in enumerate(hits):
            counts[term] = counts.get(term, 0) + 1

            if counts[term] == 1:
                covered += 1

            while covered == len(required):
                width = position - hits[left][0] + 1
                best = min(best, width)

                left_term = hits[left][1]
                counts[left_term] -= 1

                if counts[left_term] == 0:
                    covered -= 1

                left += 1

        return best

    def get_smallest_window(self, q, d):
        required = set(q.query_words)

        if not required:
            return float("inf")

        best = float("inf")

        sequences = [
            self.parse_url(d.url, token=True),
            (d.title or "").lower().split()
        ]

        for header in d.headers or []:
            sequences.append(header.lower().split())

        for anchor in d.anchors or {}:
            sequences.append(anchor.lower().split())

        for tokens in sequences:
            hits = [
                (i, term)
                for i, term in enumerate(tokens)
                if term in required
            ]

            best = min(
                best, self.smallest_span(hits, required)
            )

        body_hits = [
            (position, term)
            for term, positions in (d.body_hits or {}).items()
            if term in required
            for position in positions
        ]

        best = min(
            best, self.smallest_span(body_hits, required)
        )

        return best

    ### End your code

    def get_boost_score(self, q, d):
        window = self.get_smallest_window(q, d)
        query_length = len(set(q.query_words))

        if window == float("inf") or query_length == 0:
            return 1.0

        return 1.0 + (self.B - 1.0) * (
            query_length / window
        ) ** self.window_power


    def get_sim_score(self, q, d):
        """ Get the similarity score between a document and a query.
        Args:
            d (Document) : the document
            q (Query) : the query

        Return:
            the raw similarity score times boost
        """
        boost = self.get_boost_score(q, d)
        query_vec = self.get_query_vector(q)
        # Define normalizattion functon here or directly pass in normalize_func as shown in below cell
        # Depends on which parent class you are using 
        self.doc_weight_scheme['norm'] = self.bm25f_normalize_doc_vec #modified
        norm_doc_vec = self.get_doc_vector(q, d, self.doc_weight_scheme) #modified
        raw_score = self.get_net_score(q, query_vec, d, norm_doc_vec)

        return boost * raw_score

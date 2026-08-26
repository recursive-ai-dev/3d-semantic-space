import spacy
import networkx as nx
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.decomposition import PCA

class SemanticEngine:
    def __init__(self, model_name="en_core_web_md"):
        print(f"Loading NLP model: {model_name}...")
        self.nlp = spacy.load(model_name)
        print("Model loaded.")

    def _build_graph_and_find_base(self, doc):
        """
        Builds a dependency graph from the parsed document, calculates betweenness centrality,
        and identifies the Base Concept (highest centrality).
        """
        G = nx.DiGraph()

        # Build the graph based on syntactic dependencies
        for token in doc:
            G.add_node(token.i, text=token.text, lemma=token.lemma_, pos=token.pos_, tag=token.tag_, dep=token.dep_)
            if token.head.i != token.i:
                G.add_edge(token.head.i, token.i, label=token.dep_)

        # Calculate betweenness centrality on an undirected version of the graph
        G_undirected = G.to_undirected()
        centrality = nx.betweenness_centrality(G_undirected)

        # Find the Base Concept (the node with the highest betweenness centrality)
        if centrality:
            base_idx = max(centrality, key=centrality.get)
            base_token = doc[base_idx]
        else:
            # Fallback if graph is empty or has no edges
            base_idx = 0
            base_token = doc[0] if len(doc) > 0 else None

        return G, base_token

    def _calculate_position(self, doc, base_token):
        """
        Calculates the 3D position (X, Y, Z) for each word.
        X, Y: Semantic clustering using word embeddings and PCA.
        Z: Temporal depth based on tense (Future -> negative Z, Past -> positive Z).
        Returns a dictionary mapping token index to (X, Y, Z) tuple.
        """
        positions = {}

        # 1. Semantic Clustering (X, Y)
        # Extract word vectors for tokens that have them, ignoring others for PCA
        valid_tokens = [t for t in doc if t.has_vector]
        if len(valid_tokens) > 1:
            vectors = np.array([t.vector for t in valid_tokens])
            pca = PCA(n_components=2)
            xy_coords = pca.fit_transform(vectors)

            # Scale coordinates to a reasonable range, e.g., [-10, 10]
            max_val = np.max(np.abs(xy_coords))
            if max_val > 0:
                xy_coords = (xy_coords / max_val) * 10
        else:
            # Fallback if not enough vectors
            xy_coords = np.zeros((len(valid_tokens), 2))

        xy_map = {t.i: xy for t, xy in zip(valid_tokens, xy_coords)}

        # 2. Temporal Depth (Z)
        for token in doc:
            x, y = xy_map.get(token.i, (0.0, 0.0))

            z = 0.0
            # Simple tense heuristic based on POS tags and dependencies
            # VBD (past tense), VBN (past participle) -> Positive Z
            # MD (modal - often future like 'will'), VBG (gerund/present participle - sometimes future) -> Negative Z
            # VBP/VBZ (present) -> ~0.0 Z

            tag = token.tag_
            if tag in ['VBD', 'VBN']:
                z = 5.0  # Past recedes
            elif tag == 'MD' or (token.lemma_ == 'will'):
                z = -5.0 # Future comes forward
            elif tag in ['VBP', 'VBZ', 'VB']:
                z = 0.0  # Present is neutral

            # Shift everything relative to the Base Concept
            # Let's say we want Base Concept to be the center of gravity.
            positions[token.i] = np.array([x, y, z])

        # Shift relative to Base Concept so Base is at (0,0,0) initially
        if base_token:
            base_pos = positions.get(base_token.i, np.array([0.0, 0.0, 0.0]))
            for i in positions:
                positions[i] = positions[i] - base_pos

        return positions

    def _calculate_rotation(self, doc):
        """
        Calculates rotation (Yaw, Pitch, Roll) for each word.
        Returns a dictionary mapping token index to a scipy Rotation object.
        """
        rotations = {}
        for token in doc:
            yaw, pitch, roll = 0.0, 0.0, 0.0

            # Yaw (Y-axis): Temporal/Sentiment Compass
            # 0.0 (Future), 90.0 (Present-Positive), 180.0 (Past), 270.0 (Present-Negative)
            tag = token.tag_
            if tag in ['VBD', 'VBN']:
                yaw = 180.0
            elif tag == 'MD' or token.lemma_ == 'will':
                yaw = 0.0
            else:
                # Default present
                yaw = 90.0
                # Simple sentiment heuristic could adjust to 270.0 for negations/negative words
                if token.dep_ == 'neg' or token.lemma_ in ['no', 'not', 'never', 'fail']:
                    yaw = 270.0

            # Pitch (X-axis): Certainty vs. Ambiguity
            # Fact -> 0.0, Speculative/Question -> Pitch Up (+ degrees)
            if token.pos_ == 'PUNCT' and token.text == '?':
                pitch = 45.0
            elif tag == 'MD' and token.lemma_ in ['might', 'could', 'would']:
                pitch = 30.0

            # Roll (Z-axis): Agency
            # Active -> 0.0, Passive -> Roll (e.g., 45.0 degrees)
            if token.dep_ == 'auxpass' or token.dep_ == 'nsubjpass':
                roll = 45.0

            # Convert degrees to radians for scipy rotation, using intrinsic Euler angles (zyx or yxz, let's use YXZ)
            # Roll(Z) -> Pitch(X) -> Yaw(Y)
            r = R.from_euler('YXZ', [yaw, pitch, roll], degrees=True)
            rotations[token.i] = r

        return rotations

    def _calculate_blended_quaternion(self, doc, rotations, centrality):
        """
        Calculates a blended quaternion representing the overall prompt state.
        Uses centrality as weights for blending.
        """
        quats = []
        weights = []

        for token in doc:
            if token.i in rotations:
                quat = rotations[token.i].as_quat()
                weight = centrality.get(token.i, 0.1)  # Default small weight
                quats.append(quat)
                weights.append(weight)

        if not quats:
            return R.from_quat([0, 0, 0, 1])

        quats = np.array(quats)
        weights = np.array(weights)

        # Normalize weights
        if np.sum(weights) > 0:
            weights = weights / np.sum(weights)
        else:
            weights = np.ones(len(quats)) / len(quats)

        # Simple quaternion blending (weighted average, then normalize)
        # Note: Proper quaternion blending (SLERP) is complex for multiple quats.
        # Averaging and normalizing is a common approximation.
        blended_quat = np.average(quats, axis=0, weights=weights)
        norm = np.linalg.norm(blended_quat)
        if norm > 0:
            blended_quat /= norm
        else:
            blended_quat = np.array([0, 0, 0, 1])

        return R.from_quat(blended_quat)

    def process_prompt(self, prompt_text):
        """
        Main pipeline. Parses text, builds graph, calculates spatial properties,
        and generates a semantic representation.
        """
        doc = self.nlp(prompt_text)

        # 1. Structure
        G, base_token = self._build_graph_and_find_base(doc)

        # 2. Position
        positions = self._calculate_position(doc, base_token)

        # 3. Rotation
        rotations = self._calculate_rotation(doc)

        # 4. Blend
        # Re-calculate centrality to pass to blend
        centrality = nx.betweenness_centrality(G.to_undirected()) if len(G) > 0 else {}
        global_rotation = self._calculate_blended_quaternion(doc, rotations, centrality)

        # 5. Vantage Point & Raycast
        is_question = any(t.pos_ == 'PUNCT' and t.text == '?' for t in doc)
        intent = "QUESTION" if is_question else "STATEMENT/COMMAND"

        vantage_point = "ORBIT" if is_question else "LOCKED_90"

        # Raycast Simulation: Filter context based on spatial bounds or importance
        # For simplicity, we just order tokens by their distance from origin and centrality
        context_nodes = []
        for token in doc:
            pos = positions.get(token.i, np.array([0,0,0]))
            dist = np.linalg.norm(pos)
            cent = centrality.get(token.i, 0.0)
            score = cent / (dist + 1e-5) # High centrality, close distance -> higher score
            context_nodes.append((score, token))

        context_nodes.sort(key=lambda x: x[0], reverse=True)
        top_context = [t.text for score, t in context_nodes[:5]] # Top 5 context words

        result = {
            "base_concept": base_token.text if base_token else None,
            "global_orientation_euler": global_rotation.as_euler('YXZ', degrees=True).tolist(),
            "intent": intent,
            "vantage_point": vantage_point,
            "context_cone": top_context,
            "tokens": []
        }

        for token in doc:
            result["tokens"].append({
                "text": token.text,
                "pos": positions[token.i].tolist(),
                "rot": rotations[token.i].as_euler('YXZ', degrees=True).tolist()
            })

        return result

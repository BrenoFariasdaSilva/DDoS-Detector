import pickle
import numpy as np
import wgangp as wg
from utils.wgangp_experimental import experiments


class IdentityTransformer:
    def inverse_transform(self, x):
        return x.copy()


def test_decoder_cannot_choose_a_category_unobserved_for_the_assigned_class():
    scaler = wg.ClassConditionalFlowScaler(['Protocol'])
    setattr(scaler, 'transformers', {0: IdentityTransformer(), 1: IdentityTransformer()})
    scaler.model_feature_dim = 3
    scaler.categorical_indices = [0]
    scaler.categorical_values = {0: np.array([6, 17, 132])}
    scaler.categorical_groups = [(0, 3)]
    scaler.categorical_class_masks = [np.array([[True, True, False], [False, True, True]])]
    scaler.discrete_support = {0: {}, 1: {}}
    scores = np.array([[0.0, 0.2, 0.8], [0.8, 0.0, 0.2], [0.6, 0.4, 0.0]])
    decoded = scaler.inverse_transform(scores, np.array([0, 1, 0]))
    np.testing.assert_array_equal(decoded[:, 0], [17, 132, 6])


def test_support_cache_multiblock_ties_and_old_pickle():
    scaler = wg.ClassConditionalFlowScaler(['Total Fwd Packets'])
    setattr(scaler, "transformers", {0: IdentityTransformer(), 1: IdentityTransformer()})
    scaler.model_feature_dim = 1
    scaler.numeric_indices = [0]
    scaler.discrete_support = {0: {0: np.array([4.0, 0.0, 2.0, 2.0, -1.0, np.nan])}, 1: {0: np.array([1.0, 3.0])}}
    old = pickle.dumps(scaler)
    scaler = pickle.loads(old)
    labels = np.zeros(65542, dtype=np.int64)
    labels[-3:] = 1
    x = np.ones((len(labels), 1), dtype=np.float32)
    expected = scaler.inverse_transform(x, labels)
    with experiments(['decode_support']):
        actual = scaler.inverse_transform(x, labels)
    assert actual.tobytes() == expected.tobytes()
    assert pickle.dumps(scaler) == old
    scaler.discrete_support[0][0] = np.array([2.0, 4.0])
    expected_new = scaler.inverse_transform(x, labels)
    with experiments(['decode_support']):
        assert scaler.inverse_transform(x, labels).tobytes() == expected_new.tobytes()
    assert not np.array_equal(actual, scaler.inverse_transform(x, labels))

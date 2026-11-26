import unittest

from src.sampling import class_balanced_record_weights


class ClassBalancedSamplingTests(unittest.TestCase):
    def test_rare_emotions_receive_higher_sampling_weight(self):
        records = [
            {"emotion": "common"},
            {"emotion": "common"},
            {"emotion": "common"},
            {"emotion": "rare"},
        ]

        weights = class_balanced_record_weights(
            records,
            {"common": 3, "rare": 1},
            power=0.5,
            max_weight=4.0,
        )

        self.assertGreater(weights[-1], weights[0])

    def test_zero_power_preserves_uniform_sampling_weights(self):
        records = [{"emotion": "common"}, {"emotion": "rare"}]

        weights = class_balanced_record_weights(
            records,
            {"common": 1, "rare": 1},
            power=0,
            max_weight=4.0,
        )

        self.assertEqual(weights, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()

import os
from unittest import TestCase

from parameterized import parameterized

from qsprpred.tasks import TargetTasks

from ....extra.gpu.models.randomnets import Randomnets
from ....utils.testing.check_mixins import ModelCheckMixIn
from ....utils.testing.path_mixins import ModelDataSetsPathMixIn


class RandomnetsTest(ModelDataSetsPathMixIn, ModelCheckMixIn, TestCase):
    """This class holds the tests for the Randomnets class."""
    def setUp(self):
        """Set up the test case."""
        super().setUp()
        self.setUpPaths()

    @property
    def gridFile(self):
        """Return the path to the grid file with test
        search spaces for hyperparameter optimization.
        """
        return f"{os.path.dirname(__file__)}/test_files/search_space_test.json"

    def getModel(self, name: str, random_state: int | None = None):
        """Initialize a small Randomnets model.

        Args:
            name: Name of the model.
            random_state: Random seed to use for random operations.
        """
        return Randomnets(
            base_dir=self.generatedModelsPath,
            name=name,
            parameters={
                "n_epochs": 2,
                "dim": 16,
                "n_nns": 5,
                "batch_size": 8,
            },
            random_state=random_state,
        )

    @parameterized.expand(
        [
            (f"{'_'.join(map(str, random_state))}", random_state)
            for random_state in ([None], [1, 42], [42, 42])
        ]
    )
    def testSingleTaskModel(self, _, random_state: list[int | None]):
        """Test the Randomnets model on a regression task.

        Args:
            random_state: Seeds for the model and, if given, a comparison model.
        """
        dataset = self.createLargeTestDataSet(
            name="Randomnets_regression",
            target_props=[{"name": "CL", "task": TargetTasks.REGRESSION}],
        )
        name = "Randomnets_regression"
        model = self.getModel(name=name, random_state=random_state[0])
        self.fitTest(model, dataset, self.getDefaultPrep())
        predictor = Randomnets(name=name, base_dir=model.baseDir)

        # test if the results are (not) equal if the random state is the (not) same
        # and check if the output is the same before and after saving and loading
        if random_state[0] is not None:
            model.cleanFiles()
            comparison_model = self.getModel(name=name, random_state=random_state[1])
            self.fitTest(comparison_model, dataset, self.getDefaultPrep())
            self.predictorTest(
                predictor,
                dataset=dataset,
                comparison_model=comparison_model,
                expect_equal_result=random_state[0] == random_state[1],
            )
        else:
            self.predictorTest(predictor, dataset=dataset)

    def testMultiTaskNotSupported(self):
        """Test that fitting a multitask model raises an error."""
        dataset = self.createLargeTestDataSet(
            name="Randomnets_multitask",
            target_props=[
                {"name": "CL", "task": TargetTasks.REGRESSION},
                {"name": "fu", "task": TargetTasks.REGRESSION},
            ],
        )
        model = self.getModel(name="Randomnets_multitask")
        model.initFromData(dataset, self.getDefaultPrep())
        X, y = next(model.pipeline.applyOnDataSet(dataset, fit=True))
        with self.assertRaises(NotImplementedError):
            model.fit(X, y)

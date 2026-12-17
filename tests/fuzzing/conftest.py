import boa
import pytest

from tests.utils.constants import MATH_DEPLOYER
from tests.fuzzing.router import deploy

@pytest.fixture(scope="module")
def math_optimized(deployer):
    with boa.env.prank(deployer):
        return MATH_DEPLOYER.deploy()


@pytest.fixture(scope="module")
def math_unoptimized(deployer):
    with boa.env.prank(deployer):
        return boa.load("contracts/old/CurveCryptoSwap2Math.vy")

@pytest.fixture(scope="module")
def maths_optimized_array(deployer):
    with boa.env.prank(deployer):
        return deploy("contracts/main")

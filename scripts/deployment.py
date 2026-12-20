"""One runtime size policy for every Opt6 candidate deployment."""

MAX_RUNTIME_BYTES = 24_576


class OversizedRuntime(ValueError):
    def __init__(self, size):
        self.size = size
        super().__init__(f"runtime {size} bytes exceeds {MAX_RUNTIME_BYTES} bytes")


def deploy_checked(deployer):
    size = len(deployer.compiler_data.bytecode_runtime)
    if size > MAX_RUNTIME_BYTES:
        raise OversizedRuntime(size)
    return deployer.deploy()

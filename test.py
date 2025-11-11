import torch

# Replace this with location of the shared library:
torch.ops.load_library("opcheck_pinned_cuda.cpython-313-x86_64-linux-gnu.so")


def setup_tensors(M, *, seed=None):
    if seed is not None:
        torch.random.manual_seed(seed)
    low = -12
    high = 13
    A = torch.randint(low=low, high=high, size=(M,), dtype=torch.int32, device="cuda")
    B = torch.randint(low=low, high=high, size=(M,), dtype=torch.int32, device="cuda")
    C_pinned = torch.zeros(size=(M,), dtype=torch.int32, pin_memory=True)
    print(f"In test: A = {A.data_ptr():0x}, B = {B.data_ptr():0x}, C = {C_pinned.data_ptr():0x}")
    print(f"In test: A = {A.device}, B = {B.device}, C = {C_pinned.device}")
    return A, B, C_pinned


if __name__ == "__main__":
    M = 1024
    args = setup_tensors(M, seed=1)
    A, B, C_pinned = args
    A_ref = A.clone().cpu()
    B_ref = B.clone().cpu()
    C_ref = A_ref + B_ref
    torch.ops.opcheck_pinned.add_to_pinned(A, B, C_pinned)
    assert torch.equal(C_pinned, C_ref)

    args = setup_tensors(M, seed=1)
    torch.library.opcheck(torch.ops.opcheck_pinned.add_to_pinned.default, args)

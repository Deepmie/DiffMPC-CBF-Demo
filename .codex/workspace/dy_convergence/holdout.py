from evaluate import *


def other_frames():
    used = {(s, k) for s, k, *_ in cases()}
    for s in range(203, 208):
        for k, x, p in torch.load(f"data/idm_{s}.pt", weights_only=True):
            if (s, k) not in used:
                yield s, k, x, p, None


if __name__ == "__main__":
    evaluate("extra_smoothnewtonactivesoc", list(other_frames()), 12)

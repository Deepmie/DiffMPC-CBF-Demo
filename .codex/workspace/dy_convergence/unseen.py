from evaluate import *


def unseen():
    for s in range(208, 213):
        data = torch.load(f"data/idm_{s}.pt", weights_only=True)
        for i in np.linspace(0, len(data) - 1, min(12, len(data))).round().astype(int):
            k, x, p = data[i]
            yield s, k, x, p, None


if __name__ == "__main__":
    evaluate("unseen_" + sys.argv[1], list(unseen()), int(sys.argv[2]))

"""snapshot_download one model into a plain local directory (used by fetch_weights_local.sh)."""
import sys

from huggingface_hub import snapshot_download


def main():
    repo, dst = sys.argv[1], sys.argv[2]
    path = snapshot_download(
        repo_id=repo,
        local_dir=dst,
        allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.py"],
        ignore_patterns=["*.bin", "*.h5", "*.msgpack", "*.ot", "*.onnx", "*.tflite"],
        max_workers=8,
    )
    print("done:", path)


if __name__ == "__main__":
    main()

import torch

def check_checkpoint(file_path):
    try:
        checkpoint = torch.load(file_path, map_location='cpu')
        print("Checkpoint loaded successfully!")
        print("Checkpoint keys:", checkpoint.keys())
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Check if a checkpoint file is valid.")
    parser.add_argument("checkpoint", help="Path to the checkpoint file")
    args = parser.parse_args()
    check_checkpoint(args.checkpoint)

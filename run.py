from pathlib import Path
from tap import Tap
from src.core import config, load_config


class Args(Tap):
    config: Path = "./config/default.toml"

    def configure(self):
        self.add_argument("-c", "--config", help="Path to configuration file")


args = Args().parse_args()
load_config(args.config)
print(f"Loaded configuration for: {config.name}")
if config.debug:
    print("Debug mode enabled")
print(config.train.test)
"""Compatibility command for checking the three local source datasets."""

from energy_analysis import load_energy_data


if __name__ == "__main__":
    datasets = load_energy_data()
    for name, frame in datasets.items():
        print(f"{name.title()}: {len(frame):,} rows, columns={list(frame.columns)}")

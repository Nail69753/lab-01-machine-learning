import sys
import time
import csv
from pathlib import Path

import torch
from torch import nn
from codecarbon import EmissionsTracker

sys.path.insert(0, str(Path("lab.07/src").resolve()))

from baseline import BaselineCNN

torch.manual_seed(42)
torch.set_num_threads(1)

RESULTS = Path("lab.09/results")
RESULTS.mkdir(parents=True, exist_ok=True)

model = BaselineCNN()

model.load_state_dict(
    torch.load(
        "lab.07/checkpoints/baseline_cnn.pt",
        map_location="cpu"
    )
)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

criterion = nn.CrossEntropyLoss()

images = torch.randn(32, 1, 28, 28)
labels = torch.randint(0, 10, (32,))
sample = torch.randn(1, 1, 28, 28)

results = []


def measure(name, operation):
    tracker = EmissionsTracker(
        project_name=name,
        output_dir=str(RESULTS),
        output_file=f"{name}_emissions.csv",
        measure_power_secs=1,
        log_level="error",
        save_to_file=True
    )

    tracker.start()
    start = time.perf_counter()

    operation()

    duration = time.perf_counter() - start
    emissions = tracker.stop()

    data = tracker.final_emissions_data

    results.append({
        "workload": name,
        "duration_seconds": duration,
        "energy_kwh": data.energy_consumed,
        "emissions_kg_co2eq": emissions
    })

    print(f"\n{name}")
    print(f"Duration: {duration:.4f} seconds")
    print(f"Energy: {data.energy_consumed:.10f} kWh")
    print(f"Emissions: {emissions:.10f} kg CO2eq")


def training_run():
    model.train()

    for _ in range(100):
        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()


def inference_run():
    model.eval()

    with torch.inference_mode():
        for _ in range(10000):
            model(sample)


measure("training", training_run)

model.eval()

with torch.inference_mode():
    for _ in range(10):
        model(sample)

measure("inference", inference_run)

with open(
    RESULTS / "energy_comparison.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print("\nEnergy benchmark completed successfully!")
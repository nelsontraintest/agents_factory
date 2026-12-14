"""Write the committed Promoter Finder sample data set (seeded, safe to rerun).

Run from the project root:
  .venv/bin/python -m agents.promoter_finder.make_sample_data

It writes sample_data/*.csv in the datasets format from config.yaml: friend circles
who share local merchants and PayMe each other, bill splits after group dinners,
External (non-HSBC) PayMe friends, a few bridge customers, customer and merchant
districts, and an NPS survey for part of the book. The last circle is low-engagement
on purpose.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path
import random
from typing import Any

from agents.promoter_finder.datasets import parse_dataset_specs
from app.config_loader import PROJECT_ROOT, load_yaml_file

CONFIG_FILE = Path(__file__).resolve().parent / "config.yaml"

# Three local merchants per circle: two dining places, then one other shop.
LOCAL_MERCHANTS = [
    ("Tai Hang Hotpot", "restaurant"), ("Causeway Dim Sum", "restaurant"), ("Harbour Climb Gym", "fitness"),
    ("Sai Ying Pun Izakaya", "restaurant"), ("Kennedy Town Noodles", "food"), ("Western Pottery Studio", "leisure"),
    ("Mong Kok Skewers", "food"), ("Yau Ma Tei Bistro", "restaurant"), ("Temple Street Records", "retail"),
    ("Sha Tin Thai Kitchen", "restaurant"), ("New Town Bubble Tea", "food"), ("Shing Mun Cycles", "sport"),
    ("Sai Kung Seafood", "restaurant"), ("Pier Burger Bar", "food"), ("Hebe Haven Sailing", "leisure"),
    ("Tuen Mun Congee", "food"), ("Castle Peak Cha Chaan Teng", "restaurant"), ("Gold Coast Bowling", "leisure"),
]
CITY_MERCHANTS = [
    ("Wellcome", "grocery"), ("ParknShop", "grocery"), ("MTR Shops", "transport"),
    ("Watsons", "health"), ("Fortress", "electronics"), ("Cathay Holidays", "travel"),
    ("HKTVmall", "online"),
]
DINING = ("restaurant", "food")
TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"


class SampleBook:
    """Generate the sample customers, card spend, PayMe, locations, and survey."""

    def __init__(self, settings: dict[str, Any]) -> None:
        """Seed the generator and lay out circles, merchants, bridges, and externals."""
        self._rng = random.Random(settings["random_seed"])
        self._start = datetime.fromisoformat(settings["start_date"])
        self._days = int(settings["days"])
        self._survey_share = float(settings["survey_share"])
        count, size = int(settings["circle_count"]), int(settings["circle_size"])
        people = [f"C{index:04d}" for index in range(1, count * size + 1)]
        self.circles = [people[index * size : (index + 1) * size] for index in range(count)]
        self.untapped = self.circles[-1]
        self.hosts = [circle[0] for circle in self.circles[:-1]]
        # A bridge belongs to one circle and pays friends in the next one.
        self.bridges = {self.circles[i][3]: self.circles[i + 1] for i in range(0, count - 1, 2)}
        self.merchants = [
            {"merchant_id": f"M{index:03d}", "merchant_name": name, "mcc_category": category}
            for index, (name, category) in enumerate(LOCAL_MERCHANTS + CITY_MERCHANTS, start=1)
        ]
        self.local = [self.merchants[i * 3 : i * 3 + 3] for i in range(count)]
        self.city = self.merchants[len(LOCAL_MERCHANTS) :]
        externals = [f"X{index:04d}" for index in range(1, int(settings["external_count"]) + 1)]
        self.externals = {index: externals[index * 2 : index * 2 + 2] for index in range(count - 1)}
        self.card_rows: list[dict[str, Any]] = []
        self.payme_rows: list[dict[str, Any]] = []

    def customers(self) -> list[dict[str, Any]]:
        """Hosts are engaged premier customers; the untapped circle barely banks with us."""
        rows = []
        for circle in self.circles:
            for cid in circle:
                if cid in self.hosts:
                    segment, products, logins = "premier", self._rng.randint(4, 6), self._rng.randint(20, 40)
                elif circle is self.untapped:
                    segment, products, logins = "mass", self._rng.randint(1, 2), self._rng.randint(0, 6)
                else:
                    segment = self._rng.choice(["mass", "mass", "mass_affluent", "premier"])
                    products, logins = self._rng.randint(1, 5), self._rng.randint(2, 30)
                rows.append(
                    {
                        "customer_id": cid,
                        "segment": segment,
                        "product_count": products,
                        "digital_logins_30d": logins,
                        "tenure_months": self._rng.randint(6, 240),
                    }
                )
        return rows

    def add_everyday_spend(self) -> None:
        """Each customer shops at two local merchants and one or two city merchants."""
        for index, circle in enumerate(self.circles):
            low = circle is self.untapped
            for cid in circle:
                for merchant in self._rng.sample(self.local[index], 2):
                    for _ in range(self._rng.randint(1, 2) if low else self._rng.randint(2, 5)):
                        self._card(cid, merchant, self._random_time(), self._amount(merchant))
                for merchant in self._rng.sample(self.city, self._rng.randint(1, 2)):
                    for _ in range(self._rng.randint(1, 3)):
                        self._card(cid, merchant, self._random_time(), self._amount(merchant))
        for bridge, other_circle in self.bridges.items():
            merchant = self.local[self.circles.index(other_circle)][0]
            for _ in range(2):
                self._card(bridge, merchant, self._random_time(), self._amount(merchant))

    def add_bill_splits(self) -> None:
        """Hosts pay for group dinners by card; 2-5 friends PayMe them within hours."""
        for index, host in enumerate(self.hosts):
            friends = [cid for cid in self.circles[index] if cid != host] + self.externals[index]
            for _ in range(4 + index % 3):
                merchant = self._rng.choice([m for m in self.local[index] if m["mcc_category"] in DINING])
                paid_at = self._random_time(evening=True)
                bill = round(self._rng.uniform(700, 1800), 2)
                payers = self._rng.sample(friends, self._rng.randint(2, 5))
                self._card(host, merchant, paid_at, bill)
                for payer in payers:
                    delay = timedelta(minutes=self._rng.randint(30, 240))
                    share = bill / (len(payers) + 1) * self._rng.uniform(0.9, 1.1)
                    self._payme(payer, host, paid_at + delay, share)
        # A late repayment (10-12 hours later) that a 6-hour window should not count.
        payer_circle = self.circles[1]
        merchant = self.local[1][0]
        paid_at = self._random_time(evening=True)
        self._card(payer_circle[5], merchant, paid_at, 900.0)
        for friend in payer_circle[6:8]:
            self._payme(friend, payer_circle[5], paid_at + timedelta(hours=self._rng.randint(10, 12)), 300.0)

    def add_everyday_transfers(self) -> None:
        """Friends PayMe circle-mates, bridges PayMe the next circle, externals join in."""
        for circle in self.circles:
            low = circle is self.untapped
            for cid in circle:
                for _ in range(self._rng.randint(1, 3) if low else self._rng.randint(2, 4)):
                    friend = self._rng.choice([other for other in circle if other != cid])
                    self._payme(cid, friend, self._random_time(), self._rng.uniform(50, 400))
        for bridge, other_circle in self.bridges.items():
            for friend in self._rng.sample(other_circle, 2):
                for _ in range(2):
                    self._payme(bridge, friend, self._random_time(), self._rng.uniform(80, 300))
                    self._payme(friend, bridge, self._random_time(), self._rng.uniform(80, 300))
        for index, externals in self.externals.items():
            for external in externals:
                for friend in self._rng.sample(self.circles[index], 2):
                    self._payme(friend, external, self._random_time(), self._rng.uniform(100, 600))

    def customer_locations(self) -> list[dict[str, Any]]:
        """Each friend circle lives in its own district (small enough for SAME_DISTRICT)."""
        district_codes = ["HK-TH", "HK-SYP", "HK-MK", "HK-ST", "HK-SK", "HK-TM"]
        rows = []
        for index, circle in enumerate(self.circles):
            district = district_codes[index]
            for offset, cid in enumerate(circle):
                rows.append(
                    {
                        "customer_id": cid,
                        "district_id": district,
                        "building_id": f"{district}-B{(offset // 2) + 1}",
                        "lat": round(22.25 + index * 0.02, 4),
                        "lon": round(114.15 + offset * 0.001, 4),
                    }
                )
        return rows

    def merchant_locations(self) -> list[dict[str, Any]]:
        """Local merchants sit in their circle's district; city merchants have no row."""
        district_codes = ["HK-TH", "HK-SYP", "HK-MK", "HK-ST", "HK-SK", "HK-TM"]
        rows = []
        for index, merchants in enumerate(self.local):
            district = district_codes[index]
            for offset, merchant in enumerate(merchants):
                rows.append(
                    {
                        "merchant_id": merchant["merchant_id"],
                        "district_id": district,
                        "lat": round(22.251 + index * 0.02, 4),
                        "lon": round(114.151 + offset * 0.002, 4),
                    }
                )
        return rows

    def survey(self) -> list[dict[str, Any]]:
        """Hosts and bridges tend to score high, the untapped circle low, others vary."""
        everyone = [cid for circle in self.circles for cid in circle]
        target = round(len(everyone) * self._survey_share)
        chosen = list(self.hosts) + list(self.bridges) + self.untapped[1:3]
        others = [cid for cid in everyone if cid not in chosen]
        chosen += self._rng.sample(others, max(0, target - len(chosen)))
        rows = []
        for cid in sorted(chosen):
            if cid in self.hosts:
                score = self._rng.choice([8, 9, 10, 10])
            elif cid in self.bridges:
                score = self._rng.randint(8, 10)
            elif cid in self.untapped:
                score = self._rng.randint(3, 7)
            else:
                score = self._rng.randint(5, 10)
            rows.append({"customer_id": cid, "nps_score": score})
        return rows

    def numbered_card_rows(self) -> list[dict[str, Any]]:
        """Return card rows in time order with T000001-style IDs."""
        return _number(self.card_rows, "T")

    def numbered_payme_rows(self) -> list[dict[str, Any]]:
        """Return PayMe rows in time order with P000001-style IDs."""
        return _number(self.payme_rows, "P")

    def _card(self, cid: str, merchant: dict[str, Any], at: datetime, amount: float) -> None:
        """Record one card transaction."""
        self.card_rows.append({"customer_id": cid, **merchant, "amount": round(amount, 2), "timestamp": at})

    def _payme(self, sender: str, receiver: str, at: datetime, amount: float) -> None:
        """Record one PayMe transfer."""
        self.payme_rows.append(
            {"sender_id": sender, "receiver_id": receiver, "amount": round(amount, 2), "timestamp": at}
        )

    def _random_time(self, evening: bool = False) -> datetime:
        """Pick a time in the window: 18:30-21:00 for dinners, 08:00-22:00 otherwise."""
        day = self._start + timedelta(days=self._rng.randrange(self._days - 1))
        minute = self._rng.randint(18 * 60 + 30, 21 * 60) if evening else self._rng.randint(8 * 60, 22 * 60)
        return day + timedelta(minutes=minute)

    def _amount(self, merchant: dict[str, Any]) -> float:
        """Pick a typical amount for the merchant's category."""
        if merchant["mcc_category"] in DINING:
            return self._rng.uniform(120, 600)
        return self._rng.uniform(50, 900)


def _number(rows: list[dict[str, Any]], prefix: str) -> list[dict[str, Any]]:
    """Sort rows by time and give each a txn_id like P000001."""
    ordered = sorted(rows, key=lambda row: (row["timestamp"], str(row)))
    return [{"txn_id": f"{prefix}{index:06d}", **row} for index, row in enumerate(ordered, start=1)]


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    """Write rows with the dataset's columns in order; times as ISO text."""
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            cells = [row.get(column) for column in columns]
            writer.writerow(
                [cell.strftime(TIME_FORMAT) if isinstance(cell, datetime) else ("" if cell is None else cell) for cell in cells]
            )


def main() -> None:
    """Generate every dataset and write it to the sample folder from config.yaml."""
    config = load_yaml_file(CONFIG_FILE)
    specs = parse_dataset_specs(config["datasets"])
    book = SampleBook(config["sample_data"])

    # Step 1: Build activity in a fixed order so the seed always gives the same files.
    book.add_everyday_spend()
    book.add_bill_splits()
    book.add_everyday_transfers()
    tables = {
        "customers": book.customers(),
        "payme_transfers": book.numbered_payme_rows(),
        "card_transactions": book.numbered_card_rows(),
        "customer_locations": book.customer_locations(),
        "merchant_locations": book.merchant_locations(),
        "survey": book.survey(),
    }

    # Step 2: Write each file with the registry's column order.
    folder = PROJECT_ROOT / config["storage"]["sample_folder"]
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        spec = specs[name]
        write_csv(folder / spec.file_name, [column.name for column in spec.columns], rows)
        print(f"{spec.file_name}: {len(rows)} rows")


if __name__ == "__main__":
    main()

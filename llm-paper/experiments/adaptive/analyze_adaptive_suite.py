#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime

import pandas as pd


PROJECT = Path("/workspace/llm-paper")

RUN_DIR = (
    PROJECT
    / "results/adaptive_suite/20261123_041645"
)

SUITE_FILE = (
    RUN_DIR / "suite_summary.csv"
)

SWITCH_FILE = (
    PROJECT
    / "analysis/adaptive_policy/adaptive_switches.csv"
)


def parse_epoch(value):
    dt = datetime.fromisoformat(
        str(value)
    )

    # Pod timestamps are UTC.
    return dt.timestamp()


def metrics(
    df,
    duration_sec,
):
    if df.empty:
        return {
            "requests": 0,
            "success": 0,
            "rejected_429": 0,
            "failures": 0,
            "success_rate_pct": 0.0,
            "goodput_rps": 0.0,
            "p50_ms": None,
            "p95_ms": None,
        }

    success = df[
        df["status_code"] == 200
    ]

    rejected = int(
        (
            df["status_code"] == 429
        ).sum()
    )

    failures = (
        len(df)
        - len(success)
        - rejected
    )

    duration_sec = max(
        float(duration_sec),
        0.001,
    )

    return {
        "requests":
            len(df),

        "success":
            len(success),

        "rejected_429":
            rejected,

        "failures":
            failures,

        "success_rate_pct":
            round(
                100.0
                * len(success)
                / len(df),
                2,
            ),

        "goodput_rps":
            round(
                len(success)
                / duration_sec,
                3,
            ),

        "p50_ms":
            (
                round(
                    success[
                        "latency_ms"
                    ].quantile(0.50),
                    2,
                )
                if not success.empty
                else None
            ),

        "p95_ms":
            (
                round(
                    success[
                        "latency_ms"
                    ].quantile(0.95),
                    2,
                )
                if not success.empty
                else None
            ),
    }


suite = pd.read_csv(
    SUITE_FILE
)

switches = pd.read_csv(
    SWITCH_FILE
)

switches[
    "switch_end_epoch"
] = switches[
    "timestamp"
].apply(
    parse_epoch
)

summary_rows = []


for _, scenario in suite.iterrows():

    name = scenario[
        "scenario"
    ]

    request_file = (
        RUN_DIR
        / name
        / "requests.csv"
    )

    requests = pd.read_csv(
        request_file
    )

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    # --------------------------------------------------
    # Request integrity
    # --------------------------------------------------

    expected_requests = int(
        float(
            scenario[
                "rps"
            ]
        )
        * float(
            scenario[
                "traffic_duration_sec"
            ]
        )
    )

    actual_rows = len(
        requests
    )

    unique_ids = (
        requests[
            "request_id"
        ].nunique()
    )

    missing_rows = (
        expected_requests
        - unique_ids
    )

    print(
        "Expected requests:",
        expected_requests,
    )

    print(
        "Recorded rows:",
        actual_rows,
    )

    print(
        "Unique request IDs:",
        unique_ids,
    )

    print(
        "Missing request IDs:",
        missing_rows,
    )

    # --------------------------------------------------
    # Find runtime switch
    #
    # Use newest matching transition.
    # --------------------------------------------------

    candidates = switches[
        (
            switches[
                "from_topology"
            ]
            == scenario[
                "start_topology"
            ]
        )
        &
        (
            switches[
                "to_topology"
            ]
            == scenario[
                "expected_target"
            ]
        )
        &
        (
            switches[
                "success"
            ]
            == True
        )
    ].copy()

    if candidates.empty:

        raise RuntimeError(
            f"No successful runtime switch "
            f"found for {name}"
        )

    candidates = (
        candidates.sort_values(
            "switch_end_epoch"
        )
    )

    switch = (
        candidates.iloc[-1]
    )

    switch_end = float(
        switch[
            "switch_end_epoch"
        ]
    )

    switch_duration = float(
        switch[
            "total_switch_sec"
        ]
    )

    switch_start = (
        switch_end
        - switch_duration
    )

    print()
    print(
        "Selected switch timestamp:",
        switch["timestamp"],
    )

    print(
        "Actual switch duration:",
        switch_duration,
    )

    # --------------------------------------------------
    # Split by request dispatch time.
    # --------------------------------------------------

    traffic_start = float(
        requests[
            "send_epoch"
        ].min()
    )

    traffic_end = float(
        requests[
            "send_epoch"
        ].max()
    )

    print(
        "Traffic start epoch:",
        traffic_start,
    )

    print(
        "Switch start epoch:",
        switch_start,
    )

    print(
        "Switch end epoch:",
        switch_end,
    )

    print(
        "Traffic end epoch:",
        traffic_end,
    )

    before = requests[
        requests[
            "send_epoch"
        ]
        < switch_start
    ]

    during = requests[
        (
            requests[
                "send_epoch"
            ]
            >= switch_start
        )
        &
        (
            requests[
                "send_epoch"
            ]
            < switch_end
        )
    ]

    after = requests[
        requests[
            "send_epoch"
        ]
        >= switch_end
    ]

    before_duration = max(
        switch_start
        - traffic_start,
        0.001,
    )

    during_duration = max(
        switch_duration,
        0.001,
    )

    after_duration = max(
        traffic_end
        - switch_end,
        0.001,
    )

    before_m = metrics(
        before,
        before_duration,
    )

    during_m = metrics(
        during,
        during_duration,
    )

    after_m = metrics(
        after,
        after_duration,
    )

    print()
    print("BEFORE SWITCH")

    for key, value in (
        before_m.items()
    ):
        print(
            f"  {key}: {value}"
        )

    print()
    print("DURING SWITCH")

    for key, value in (
        during_m.items()
    ):
        print(
            f"  {key}: {value}"
        )

    print()
    print("AFTER SWITCH")

    for key, value in (
        after_m.items()
    ):
        print(
            f"  {key}: {value}"
        )

    goodput_gain = (
        after_m[
            "goodput_rps"
        ]
        - before_m[
            "goodput_rps"
        ]
    )

    if (
        before_m["p95_ms"]
        is not None
        and after_m["p95_ms"]
        is not None
        and before_m["p95_ms"] > 0
    ):

        p95_improvement = (
            100.0
            * (
                before_m[
                    "p95_ms"
                ]
                - after_m[
                    "p95_ms"
                ]
            )
            / before_m[
                "p95_ms"
            ]
        )

    else:

        p95_improvement = None

    summary_rows.append({
        "scenario":
            name,

        "from_topology":
            scenario[
                "start_topology"
            ],

        "to_topology":
            scenario[
                "expected_target"
            ],

        "actual_switch_sec":
            round(
                switch_duration,
                3,
            ),

        "expected_requests":
            expected_requests,

        "recorded_requests":
            unique_ids,

        "missing_requests":
            missing_rows,

        "before_goodput_rps":
            before_m[
                "goodput_rps"
            ],

        "after_goodput_rps":
            after_m[
                "goodput_rps"
            ],

        "observed_goodput_gain_rps":
            round(
                goodput_gain,
                3,
            ),

        "before_p95_ms":
            before_m[
                "p95_ms"
            ],

        "after_p95_ms":
            after_m[
                "p95_ms"
            ],

        "p95_improvement_pct":
            (
                round(
                    p95_improvement,
                    2,
                )
                if p95_improvement
                is not None
                else None
            ),

        "during_requests":
            during_m[
                "requests"
            ],

        "during_success":
            during_m[
                "success"
            ],

        "during_429":
            during_m[
                "rejected_429"
            ],

        "during_failures":
            during_m[
                "failures"
            ],
    })


output = pd.DataFrame(
    summary_rows
)

output_file = (
    RUN_DIR
    / "adaptive_analysis.csv"
)

output.to_csv(
    output_file,
    index=False,
)

print()
print("=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print(
    output.to_string(
        index=False
    )
)

print()
print(
    "Saved ->",
    output_file,
)

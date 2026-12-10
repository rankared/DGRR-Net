from __future__ import annotations
import numpy as np
import heapq, math
from typing import Any, Dict
from scipy.ndimage import binary_erosion

PIXEL_SIZE_METRES = 1.0

PIXEL_AREA_M2 = PIXEL_SIZE_METRES ** 2

HYDROLOGY_BUFFER_PIXELS = 8

PRIMARY_SINK_THRESHOLD_M = 0.10

PRIMARY_STREAM_THRESHOLD_M2 = 1000.0

D8_OFFSETS = [
    (-1,  0),   # 0: N
    (-1,  1),   # 1: NE
    ( 0,  1),   # 2: E
    ( 1,  1),   # 3: SE
    ( 1,  0),   # 4: S
    ( 1, -1),   # 5: SW
    ( 0, -1),   # 6: W
    (-1, -1),   # 7: NW
]

D8_DISTANCES = np.asarray(
    [
        1.0,
        math.sqrt(2.0),
        1.0,
        math.sqrt(2.0),
        1.0,
        math.sqrt(2.0),
        1.0,
        math.sqrt(2.0),
    ],
    dtype=np.float64,
)

def hydrology_evaluation_mask(
    valid_mask: np.ndarray,
    buffer_pixels: int,
) -> np.ndarray:
    valid = np.asarray(
        valid_mask,
        dtype=bool,
    )

    structure_size = (
        2 * buffer_pixels
        + 1
    )

    structure = np.ones(
        (
            structure_size,
            structure_size,
        ),
        dtype=bool,
    )

    return binary_erosion(
        valid,
        structure=structure,
        border_value=0,
    )

def priority_flood_fill(
    dem: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    dem = np.asarray(
        dem,
        dtype=np.float64,
    )

    valid = np.asarray(
        valid_mask,
        dtype=bool,
    )

    if dem.shape != valid.shape:
        raise AssertionError(
            "DEM and validity-mask shapes differ."
        )

    height, width = dem.shape

    filled = np.full(
        dem.shape,
        np.nan,
        dtype=np.float64,
    )

    filled[valid] = dem[valid]

    processing_rank = np.full(
        dem.shape,
        -1,
        dtype=np.int64,
    )

    visited = np.zeros(
        dem.shape,
        dtype=bool,
    )

    one_pixel_interior = binary_erosion(
        valid,
        structure=np.ones(
            (3, 3),
            dtype=bool,
        ),
        border_value=0,
    )

    boundary = (
        valid
        & ~one_pixel_interior
    )

    boundary_indices = np.flatnonzero(
        boundary.ravel()
    )

    if boundary_indices.size == 0:
        raise AssertionError(
            "Priority-Flood found no valid boundary cells."
        )

    heap = []

    for flat_index in boundary_indices:
        row = int(
            flat_index // width
        )

        column = int(
            flat_index % width
        )

        visited[
            row,
            column,
        ] = True

        heapq.heappush(
            heap,
            (
                float(
                    filled[
                        row,
                        column,
                    ]
                ),
                int(
                    flat_index
                ),
            ),
        )

    rank = 0

    while heap:
        current_elevation, flat_index = (
            heapq.heappop(
                heap
            )
        )

        row = int(
            flat_index // width
        )

        column = int(
            flat_index % width
        )

        processing_rank[
            row,
            column,
        ] = rank

        rank += 1

        for row_offset, column_offset in D8_OFFSETS:
            neighbour_row = (
                row
                + row_offset
            )

            neighbour_column = (
                column
                + column_offset
            )

            if (
                neighbour_row < 0
                or neighbour_row >= height
                or neighbour_column < 0
                or neighbour_column >= width
            ):
                continue

            if not valid[
                neighbour_row,
                neighbour_column,
            ]:
                continue

            if visited[
                neighbour_row,
                neighbour_column,
            ]:
                continue

            visited[
                neighbour_row,
                neighbour_column,
            ] = True

            neighbour_original = float(
                dem[
                    neighbour_row,
                    neighbour_column,
                ]
            )

            neighbour_filled = max(
                neighbour_original,
                current_elevation,
            )

            filled[
                neighbour_row,
                neighbour_column,
            ] = neighbour_filled

            neighbour_flat_index = (
                neighbour_row
                * width
                + neighbour_column
            )

            heapq.heappush(
                heap,
                (
                    float(
                        neighbour_filled
                    ),
                    int(
                        neighbour_flat_index
                    ),
                ),
            )

    if not visited[valid].all():
        raise AssertionError(
            "Priority-Flood did not visit all valid cells."
        )

    fill_depth = np.full(
        dem.shape,
        np.nan,
        dtype=np.float64,
    )

    fill_depth[valid] = np.maximum(
        filled[valid]
        - dem[valid],
        0.0,
    )

    finite_filled = filled[
        valid
    ]

    relief = float(
        np.max(
            finite_filled
        )
        - np.min(
            finite_filled
        )
    )

    elevation_scale = max(
        1.0,
        relief,
        float(
            np.max(
                np.abs(
                    finite_filled
                )
            )
        ),
    )

    epsilon = (
        elevation_scale
        * 1e-12
    )

    conditioned = np.full(
        dem.shape,
        np.nan,
        dtype=np.float64,
    )

    conditioned[valid] = (
        filled[valid]
        + epsilon
        * processing_rank[
            valid
        ].astype(
            np.float64
        )
    )

    return {
        "filled_dem": filled,
        "fill_depth": fill_depth,
        "processing_rank": (
            processing_rank
        ),
        "conditioned_dem": (
            conditioned
        ),
        "epsilon": float(
            epsilon
        ),
    }

def deterministic_d8(
    conditioned_dem: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    conditioned = np.asarray(
        conditioned_dem,
        dtype=np.float64,
    )

    valid = np.asarray(
        valid_mask,
        dtype=bool,
    )

    height, width = conditioned.shape

    direction_codes = np.full(
        conditioned.shape,
        -1,
        dtype=np.int8,
    )

    receiver_flat = np.full(
        conditioned.shape,
        -1,
        dtype=np.int64,
    )

    valid_flat_indices = np.flatnonzero(
        valid.ravel()
    )

    tolerance = 1e-15

    for flat_index in valid_flat_indices:
        row = int(
            flat_index // width
        )

        column = int(
            flat_index % width
        )

        current_elevation = float(
            conditioned[
                row,
                column,
            ]
        )

        best_code = -1
        best_receiver = -1
        best_slope = 0.0

        for direction_code, (
            row_offset,
            column_offset,
        ) in enumerate(
            D8_OFFSETS
        ):
            neighbour_row = (
                row
                + row_offset
            )

            neighbour_column = (
                column
                + column_offset
            )

            if (
                neighbour_row < 0
                or neighbour_row >= height
                or neighbour_column < 0
                or neighbour_column >= width
            ):
                continue

            if not valid[
                neighbour_row,
                neighbour_column,
            ]:
                continue

            neighbour_elevation = float(
                conditioned[
                    neighbour_row,
                    neighbour_column,
                ]
            )

            slope = (
                current_elevation
                - neighbour_elevation
            ) / D8_DISTANCES[
                direction_code
            ]

            if slope <= 0.0:
                continue

            if (
                slope
                > best_slope
                + tolerance
            ):
                best_slope = slope
                best_code = (
                    direction_code
                )

                best_receiver = (
                    neighbour_row
                    * width
                    + neighbour_column
                )

            elif (
                abs(
                    slope
                    - best_slope
                )
                <= tolerance
                and best_code >= 0
                and direction_code
                < best_code
            ):
                best_code = (
                    direction_code
                )

                best_receiver = (
                    neighbour_row
                    * width
                    + neighbour_column
                )

        direction_codes[
            row,
            column,
        ] = np.int8(
            best_code
        )

        receiver_flat[
            row,
            column,
        ] = np.int64(
            best_receiver
        )

    return {
        "direction_codes": (
            direction_codes
        ),
        "receiver_flat": (
            receiver_flat
        ),
    }

def flow_accumulation_area(
    conditioned_dem: np.ndarray,
    valid_mask: np.ndarray,
    receiver_flat: np.ndarray,
) -> np.ndarray:
    conditioned = np.asarray(
        conditioned_dem,
        dtype=np.float64,
    )

    valid = np.asarray(
        valid_mask,
        dtype=bool,
    )

    receiver_flat = np.asarray(
        receiver_flat,
        dtype=np.int64,
    )

    height, width = conditioned.shape

    accumulation = np.zeros(
        conditioned.shape,
        dtype=np.float64,
    )

    accumulation[
        valid
    ] = PIXEL_AREA_M2

    valid_flat_indices = np.flatnonzero(
        valid.ravel()
    )

    descending_order = (
        valid_flat_indices[
            np.argsort(
                conditioned.ravel()[
                    valid_flat_indices
                ],
                kind="mergesort",
            )[::-1]
        ]
    )

    accumulation_flat = (
        accumulation.ravel()
    )

    receiver_values = (
        receiver_flat.ravel()
    )

    for flat_index in descending_order:
        receiver = int(
            receiver_values[
                flat_index
            ]
        )

        if receiver >= 0:
            accumulation_flat[
                receiver
            ] += accumulation_flat[
                flat_index
            ]

    accumulation[
        ~valid
    ] = np.nan

    return accumulation

def compute_hydrology_fields(
    dem: np.ndarray,
    valid_mask: np.ndarray,
) -> Dict[str, Any]:
    valid = np.asarray(
        valid_mask,
        dtype=bool,
    )

    priority_flood = (
        priority_flood_fill(
            dem,
            valid,
        )
    )

    routing = deterministic_d8(
        priority_flood[
            "conditioned_dem"
        ],
        valid,
    )

    accumulation_area = (
        flow_accumulation_area(
            priority_flood[
                "conditioned_dem"
            ],
            valid,
            routing[
                "receiver_flat"
            ],
        )
    )

    log_accumulation = np.full(
        accumulation_area.shape,
        np.nan,
        dtype=np.float64,
    )

    log_accumulation[
        valid
    ] = np.log10(
        1.0
        + accumulation_area[
            valid
        ]
    )

    evaluation_mask = (
        hydrology_evaluation_mask(
            valid,
            HYDROLOGY_BUFFER_PIXELS,
        )
    )

    outlet_count = int(
        np.sum(
            (
                routing[
                    "direction_codes"
                ]
                < 0
            )
            & valid
        )
    )

    return {
        "filled_dem": priority_flood[
            "filled_dem"
        ],
        "fill_depth": priority_flood[
            "fill_depth"
        ],
        "conditioned_dem": priority_flood[
            "conditioned_dem"
        ],
        "epsilon": priority_flood[
            "epsilon"
        ],
        "direction_codes": routing[
            "direction_codes"
        ],
        "receiver_flat": routing[
            "receiver_flat"
        ],
        "flow_accumulation_area_m2": (
            accumulation_area
        ),
        "log10_flow_accumulation": (
            log_accumulation
        ),
        "hydrology_eval_mask": (
            evaluation_mask
        ),
        "outlet_count": (
            outlet_count
        ),
    }

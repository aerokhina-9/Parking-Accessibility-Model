from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import Point
from shapely.strtree import STRtree

from .graph_utils import explode_lines, iter_segments
from .parking_config import GraphBuildConfig, ModelConfig


logger = logging.getLogger(__name__)


class ParkingAccessibilityModel:
    """
    Core model: builds the walking graph, computes OD-matrix and runs
    the iterative parking allocation with competition.
    """

    def __init__(
        self,
        roads: gpd.GeoDataFrame,
        origins: gpd.GeoDataFrame,
        parks: gpd.GeoDataFrame,
        origin_id_col: str,
        origin_demand_col: str,
        park_id_col: str,
        park_capacity_col: str,
        graph_cfg: Optional[GraphBuildConfig] = None,
        model_cfg: Optional[ModelConfig] = None,
    ):
        self.roads = roads.copy()
        self.origins = origins.copy()
        self.parks = parks.copy()

        self.origin_id_col = origin_id_col
        self.origin_demand_col = origin_demand_col
        self.park_id_col = park_id_col
        self.park_capacity_col = park_capacity_col

        self.graph_cfg = graph_cfg or GraphBuildConfig()
        self.model_cfg = model_cfg or ModelConfig()

        self._metric_crs = None  # chosen later
        self.G: Optional[nx.Graph] = None

        self._node_points: Optional[List[Point]] = None
        self._node_ids: Optional[List[int]] = None
        self._node_tree: Optional[STRtree] = None

        self.od_: Optional[pd.DataFrame] = None
        self.origin_out_: Optional[pd.DataFrame] = None
        self.park_out_: Optional[pd.DataFrame] = None
        self.pair_out_: Optional[pd.DataFrame] = None
        self.iter_log_: Optional[pd.DataFrame] = None

    # -------- CRS handling --------

    def _ensure_metric_crs(self) -> None:
        """
        Reproject inputs to a metric CRS for distance/time computations and snapping.
        Uses GeoPandas estimate_utm_crs for the roads layer centroid.
        """
        logger.info("Ensuring metric CRS for roads, origins and parks.")
        if self.roads.crs is None:
            raise ValueError(
                "roads layer has no CRS. Please set roads.crs before running."
            )
        if self.origins.crs is None or self.parks.crs is None:
            raise ValueError("origins/parks layers must have CRS set.")

        # Choose UTM based on roads extent
        self._metric_crs = self.roads.estimate_utm_crs()
        self.roads = self.roads.to_crs(self._metric_crs)
        self.origins = self.origins.to_crs(self._metric_crs)
        self.parks = self.parks.to_crs(self._metric_crs)
        logger.info("Reprojected data to metric CRS: %s", self._metric_crs)

    # -------- Graph building --------

    def build_graph(self) -> nx.Graph:
        """
        Build a NetworkX graph from the roads line layer.

        Nodes: unique coordinate pairs (x,y) from line vertices.
        Edges: between consecutive vertices with weight 'time_min'.

        Weight logic:
          - if graph_cfg.time_field exists in roads -> use its value for all segments of that feature
          - else compute from length and walking speed (or feature speed if provided)
        """
        logger.info("Building walking graph from %d road features.", len(self.roads))
        self._ensure_metric_crs()
        cfg = self.graph_cfg

        G = nx.Graph() if cfg.bidirectional else nx.DiGraph()

        # walking speed m/min
        walk_m_per_min = (cfg.walking_speed_kmh * 1000.0) / 60.0

        time_field = (
            cfg.time_field
            if cfg.time_field and cfg.time_field in self.roads.columns
            else None
        )
        speed_field = (
            cfg.speed_field_kmh
            if cfg.speed_field_kmh and cfg.speed_field_kmh in self.roads.columns
            else None
        )

        for _, row in self.roads.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue

            feat_time = None
            feat_speed_m_per_min = None

            if time_field is not None:
                # value is assumed to be minutes for the whole feature; we split proportionally by segment length
                try:
                    feat_time = float(row[time_field])
                except Exception:
                    feat_time = None

            if speed_field is not None:
                try:
                    sp_kmh = float(row[speed_field])
                    feat_speed_m_per_min = (sp_kmh * 1000.0) / 60.0
                except Exception:
                    feat_speed_m_per_min = None

            for line in explode_lines(geom):
                # If a single time value per feature is given, distribute it by length fractions
                total_len = line.length
                segments = list(iter_segments(line))
                if not segments:
                    continue

                # precompute segment lengths
                seg_lens = []
                for a, b in segments:
                    seg_lens.append(Point(a).distance(Point(b)))
                seg_lens = np.asarray(seg_lens, dtype=float)
                seg_total = float(seg_lens.sum()) if seg_lens.sum() > 0 else 0.0

                for (a, b), seg_len in zip(segments, seg_lens):
                    u = a
                    v = b
                    # compute time
                    if feat_time is not None and seg_total > 0:
                        time_min = feat_time * (seg_len / seg_total)
                    else:
                        sp = feat_speed_m_per_min or walk_m_per_min
                        time_min = seg_len / sp if sp > 0 else 0.0

                    # add edge: if multiple edges between same nodes appear, keep the smallest time
                    if G.has_edge(u, v):
                        if time_min < G[u][v]["time_min"]:
                            G[u][v]["time_min"] = time_min
                            G[u][v]["length_m"] = seg_len
                    else:
                        G.add_edge(u, v, time_min=time_min, length_m=seg_len)

        self.G = G
        self._build_spatial_index_for_nodes()
        logger.info(
            "Graph built: %d nodes, %d edges.", self.G.number_of_nodes(), self.G.number_of_edges()
        )
        return G

    def _build_spatial_index_for_nodes(self) -> None:
        """Build STRtree for graph nodes for fast snapping."""
        if self.G is None:
            raise RuntimeError("Graph is not built yet.")
        nodes = list(self.G.nodes)
        pts = [Point(xy) for xy in nodes]
        self._node_points = pts
        self._node_ids = list(range(len(pts)))  # local indices
        self._node_tree = STRtree(pts)
        logger.info("Built spatial index for %d graph nodes.", len(pts))

    def _snap_to_nearest_node(self, pt: Point) -> Tuple[float, float]:
        """Return the nearest graph node (x,y) to the point."""
        if self._node_tree is None or self._node_points is None:
            raise RuntimeError("Node spatial index not built.")
        # query nearest
        nearest_geom = self._node_tree.nearest(pt)
        # Shapely 2.x: STRtree.nearest returns geometry itself.
        # Shapely 1.x: STRtree.nearest returns integer index.
        if isinstance(nearest_geom, (int, np.integer)):
            geom = self._node_points[int(nearest_geom)]
        else:
            geom = nearest_geom
        return (geom.x, geom.y)

    # -------- OD matrix creation --------

    def compute_od_matrix(self) -> pd.DataFrame:
        """
        Compute OD matrix origin->park shortest path times on the road graph.

        Keeps only parks reachable within cutoff_min.

        Returns DataFrame with columns:
            origin_id, destination_id, t_min, C, D
        """
        logger.info("Computing OD matrix (cutoff=%.2f min).", self.model_cfg.cutoff_min)
        if self.G is None:
            self.build_graph()

        cutoff = float(self.model_cfg.cutoff_min)

        # snap origins/parks to nodes
        origins_nodes = {}
        for _, r in self.origins.iterrows():
            oid = int(r[self.origin_id_col])
            origins_nodes[oid] = self._snap_to_nearest_node(r.geometry)

        parks_nodes = {}
        for _, r in self.parks.iterrows():
            pid = int(r[self.park_id_col])
            parks_nodes[pid] = self._snap_to_nearest_node(r.geometry)

        park_node_to_id: Dict[Tuple[float, float], List[int]] = {}
        for pid, n in parks_nodes.items():
            park_node_to_id.setdefault(n, []).append(pid)

        # demand and capacity series
        demand = (
            self.origins.set_index(self.origin_id_col)[self.origin_demand_col]
            .astype(float)
            .to_dict()
        )
        cap = (
            self.parks.set_index(self.park_id_col)[self.park_capacity_col]
            .astype(float)
            .to_dict()
        )

        rows = []
        # For each origin, run single-source dijkstra up to cutoff
        for oid, o_node in origins_nodes.items():
            if o_node not in self.G:
                continue

            dist = nx.single_source_dijkstra_path_length(
                self.G, o_node, cutoff=cutoff, weight="time_min"
            )
            # keep only nodes that correspond to parkings
            for node, t in dist.items():
                if node in park_node_to_id:
                    for pid in park_node_to_id[node]:
                        rows.append(
                            {
                                "origin_id": oid,
                                "destination_id": pid,
                                "t_min": float(t),
                                "C": float(cap.get(pid, 0.0)),
                                "D": float(demand.get(oid, 0.0)),
                            }
                        )

        od = pd.DataFrame(rows)
        if od.empty:
            raise RuntimeError(
                "OD matrix is empty: no parks reachable within cutoff or snapping/graph issue."
            )

        # Add probability
        p_func = self.model_cfg.p_func
        if p_func is None:
            from .probability import p_walk_exponential
            p_func = p_walk_exponential
        od["p"] = p_func(od["t_min"].to_numpy())
        od = od[od["p"] > 0].copy()

        # sanity checks
        # D constant per origin, C constant per destination
        if od.groupby("origin_id")["D"].nunique().max() > 1:
            raise ValueError(
                "OD has varying D within an origin_id. Check origin demand join."
            )
        if od.groupby("destination_id")["C"].nunique().max() > 1:
            raise ValueError(
                "OD has varying C within a destination_id. Check park capacities join."
            )

        self.od_ = od
        logger.info(
            "OD matrix computed: %d pairs, %d origins, %d parks.",
            len(od),
            od["origin_id"].nunique(),
            od["destination_id"].nunique(),
        )
        return od

    # -------- Iterative allocation --------

    def run_allocation(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Compute OD (if needed) and run iterative allocation.
        Produces:
          - origin_out_: per-origin (quartal) metrics
          - park_out_: per-parking metrics
        """
        if self.od_ is None:
            self.compute_od_matrix()

        od = self.od_.copy()
        cfg = self.model_cfg

        logger.info(
            "Starting iterative allocation: %d OD pairs, %d origins, %d parks.",
            len(od),
            od["origin_id"].nunique(),
            od["destination_id"].nunique(),
        )

        # Demand per origin and capacity per park
        demand_s = od.groupby("origin_id")["D"].first().astype(float)
        cap_s = od.groupby("destination_id")["C"].first().astype(float)

        origin_out, park_out, pair_out, iter_log = self._allocate_iterative_from_od(
            od_df=od,
            demand_s=demand_s,
            cap_s=cap_s,
            origin_col="origin_id",
            park_col="destination_id",
            p_col="p",
            max_iter=cfg.max_iter,
            tol=cfg.tol,
            log_every=cfg.log_every,
            verbose=cfg.verbose,
        )

        self.origin_out_ = origin_out
        self.park_out_ = park_out
        self.pair_out_ = pair_out
        self.iter_log_ = iter_log

        logger.info(
            "Allocation finished. Origins: %d, parks: %d.", len(origin_out), len(park_out)
        )

        return origin_out, park_out

    @staticmethod
    def _allocate_iterative_from_od(
        od_df: pd.DataFrame,
        demand_s: pd.Series,
        cap_s: pd.Series,
        origin_col: str = "origin_id",
        park_col: str = "destination_id",
        p_col: str = "p",
        max_iter: int = 300,
        tol: float = 1e-9,
        log_every: int = 1,
        verbose: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Iterative allocation with competition:

        Aik = Crem_k * p(tik)
        origin allocates remaining demand proportionally to Aik
        parking caps by remaining capacity (competition via scaling)
        update and repeat until moved < tol or no active pairs
        """
        od = od_df[[origin_col, park_col, p_col]].copy()
        od["allocated_x"] = 0.0

        origins = od[origin_col].to_numpy()
        parks = od[park_col].to_numpy()
        p = od[p_col].to_numpy(dtype=float)

        uniq_o = pd.Index(np.unique(origins))
        uniq_k = pd.Index(np.unique(parks))

        o_pos = uniq_o.get_indexer(origins)
        k_pos = uniq_k.get_indexer(parks)

        d0 = demand_s.reindex(uniq_o).fillna(0.0).to_numpy(dtype=float)
        c0 = cap_s.reindex(uniq_k).fillna(0.0).to_numpy(dtype=float)

        d_rem = d0.copy()
        c_rem = c0.copy()

        iter_logs: List[Dict] = []

        for it in range(max_iter):
            # Effective capacity weights per pair
            A = c_rem[k_pos] * p

            # sumA per origin
            sumA = np.bincount(o_pos, weights=A, minlength=len(uniq_o))

            active = (sumA[o_pos] > 0) & (d_rem[o_pos] > 0) & (c_rem[k_pos] > 0)

            if it % log_every == 0:
                iter_logs.append(
                    {
                        "iter": it,
                        "stage": "pre",
                        "active_origins": int(np.unique(o_pos[active]).size),
                        "active_parks": int(np.unique(k_pos[active]).size),
                        "pairs_active": int(active.sum()),
                        "total_demand_remaining": float(d_rem.sum()),
                        "total_capacity_remaining": float(c_rem.sum()),
                    }
                )

            if not np.any(active):
                if verbose:
                    print(
                        f"[iter {it}] stop: no active pairs (no demand or no capacity reachable)."
                    )
                break

            # shares
            sik = np.zeros_like(A)
            sik[active] = A[active] / sumA[o_pos][active]

            # tentative allocation
            x = np.zeros_like(A)
            x[active] = d_rem[o_pos][active] * sik[active]

            park_tot = np.bincount(k_pos, weights=x, minlength=len(uniq_k))

            scale = np.ones_like(park_tot)
            over = park_tot > (c_rem + 1e-12)
            scale[over] = c_rem[over] / park_tot[over]

            x_acc = x * scale[k_pos]
            moved = float(x_acc.sum())

            park_acc = np.bincount(k_pos, weights=x_acc, minlength=len(uniq_k))
            orig_acc = np.bincount(o_pos, weights=x_acc, minlength=len(uniq_o))
            filled_now = int(((c_rem - park_acc) <= 1e-9).sum())

            if it % log_every == 0:
                iter_logs.append(
                    {
                        "iter": it,
                        "stage": "post",
                        "moved": moved,
                        "oversubscribed_parks": int(over.sum()),
                        "parks_filled_now": filled_now,
                        "max_origin_served_this_iter": float(orig_acc.max())
                        if orig_acc.size
                        else 0.0,
                        "max_park_received_this_iter": float(park_acc.max())
                        if park_acc.size
                        else 0.0,
                    }
                )

            if verbose and (it % log_every == 0):
                print(
                    f"[iter {it}] moved={moved:.3f} | oversubscribed_parks={int(over.sum())} "
                    f"| parks_filled_now={filled_now} | demand_rem={d_rem.sum():.3f} | cap_rem={c_rem.sum():.3f}"
                )

            if moved < tol:
                if verbose:
                    print(f"[iter {it}] stop: moved < tol ({moved:.3e} < {tol}).")
                break

            # update remaining
            c_rem = c_rem - park_acc
            d_rem = d_rem - orig_acc
            od["allocated_x"] += x_acc

        used = c0 - c_rem
        park_out = pd.DataFrame(
            {
                park_col: uniq_k.to_numpy(),
                "capacity_init": c0,
                "used": used,
                "capacity_rem": c_rem,
                "park_load": np.where(c0 > 0, used / c0, np.nan),
            }
        )

        served = d0 - d_rem
        unserved = d_rem

        # remaining effective places for each origin after competition:
        A_final = c_rem[k_pos] * p
        remaining_eff = np.bincount(
            o_pos, weights=A_final, minlength=len(uniq_o)
        )

        provided = served + remaining_eff
        origin_out = pd.DataFrame(
            {
                origin_col: uniq_o.to_numpy(),
                "demand": d0,
                "served": served,
                "unserved": unserved,
                "remaining_effective": remaining_eff,
                "provided": provided,
                "coverage": np.where(d0 > 0, served / d0, np.nan),
                "search_load": np.where(provided > 0, d0 / provided, np.inf),
            }
        )

        pair_out = od[[origin_col, park_col, "allocated_x"]].copy()
        iter_log_df = pd.DataFrame(iter_logs)
        return origin_out, park_out, pair_out, iter_log_df

    # -------- Export results to GeoPackage (EPSG:4326) --------

    def export_results(
        self,
        out_gpkg_path: str,
        origins_layer_name: str = "origins_result",
        parks_layer_name: str = "parks_result",
    ) -> None:
        """
        Write two output layers to a GeoPackage in EPSG:4326.

        Requires run_allocation() beforehand.
        """
        if self.origin_out_ is None or self.park_out_ is None:
            raise RuntimeError("Run run_allocation() before export_results().")

        # merge metrics back to geometries (currently in metric CRS)
        origins_res = self.origins.merge(
            self.origin_out_,
            left_on=self.origin_id_col,
            right_on="origin_id",
            how="left",
        )
        parks_res = self.parks.merge(
            self.park_out_,
            left_on=self.park_id_col,
            right_on="destination_id",
            how="left",
        )

        # convert to EPSG:4326
        origins_res = origins_res.to_crs(epsg=4326)
        parks_res = parks_res.to_crs(epsg=4326)

        # write
        origins_res.to_file(out_gpkg_path, layer=origins_layer_name, driver="GPKG")
        parks_res.to_file(out_gpkg_path, layer=parks_layer_name, driver="GPKG")

    def export_logs(self, out_csv_path: str) -> None:
        """Optional: save iteration logs."""
        if self.iter_log_ is None:
            raise RuntimeError("No logs available. Run run_allocation() first.")
        self.iter_log_.to_csv(out_csv_path, index=False)


__all__ = ["ParkingAccessibilityModel"]



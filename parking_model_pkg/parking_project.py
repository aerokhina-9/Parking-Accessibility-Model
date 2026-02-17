from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import geopandas as gpd

from .parking_config import GraphBuildConfig, ModelConfig
from .parking_core import ParkingAccessibilityModel
from .visualization import create_all_visualizations


logger = logging.getLogger(__name__)


class ParkingProject:
    """
    High-level OOP wrapper around `ParkingAccessibilityModel`.

    This class represents a single project run: it is responsible for
    loading data (optionally from files), configuring the model, running
    the full workflow and exporting results.
    """

    def __init__(
        self,
        roads: gpd.GeoDataFrame,
        origins: gpd.GeoDataFrame,
        parks: gpd.GeoDataFrame,
        *,
        origin_id_col: str = "origin_id",
        origin_demand_col: str = "D",
        park_id_col: str = "destination_id",
        park_capacity_col: str = "C",
        graph_cfg: Optional[GraphBuildConfig] = None,
        model_cfg: Optional[ModelConfig] = None,
        out_gpkg_path: Optional[str] = None,
    ) -> None:
        logger.info("Initializing ParkingProject.")
        self.roads = roads
        self.origins = origins
        self.parks = parks

        self.out_gpkg_path = out_gpkg_path

        self.model = ParkingAccessibilityModel(
            roads=self.roads,
            origins=self.origins,
            parks=self.parks,
            origin_id_col=origin_id_col,
            origin_demand_col=origin_demand_col,
            park_id_col=park_id_col,
            park_capacity_col=park_capacity_col,
            graph_cfg=graph_cfg,
            model_cfg=model_cfg,
        )

    @classmethod
    def from_files(
        cls,
        roads_path: str,
        origins_path: str,
        parks_path: str,
        *,
        roads_layer: Optional[str] = None,
        origins_layer: Optional[str] = None,
        parks_layer: Optional[str] = None,
        origin_id_col: str = "origin_id",
        origin_demand_col: str = "D",
        park_id_col: str = "destination_id",
        park_capacity_col: str = "C",
        graph_cfg: Optional[GraphBuildConfig] = None,
        model_cfg: Optional[ModelConfig] = None,
        out_gpkg_path: Optional[str] = None,
    ) -> "ParkingProject":
        """
        Create a project instance directly from geospatial files.
        """
        logger.info(
            "Loading input data from files: roads=%s, origins=%s, parks=%s",
            roads_path,
            origins_path,
            parks_path,
        )
        roads = (
            gpd.read_file(roads_path, layer=roads_layer)
            if roads_layer
            else gpd.read_file(roads_path)
        )
        origins = (
            gpd.read_file(origins_path, layer=origins_layer)
            if origins_layer
            else gpd.read_file(origins_path)
        )
        parks = (
            gpd.read_file(parks_path, layer=parks_layer)
            if parks_layer
            else gpd.read_file(parks_path)
        )

        return cls(
            roads=roads,
            origins=origins,
            parks=parks,
            origin_id_col=origin_id_col,
            origin_demand_col=origin_demand_col,
            park_id_col=park_id_col,
            park_capacity_col=park_capacity_col,
            graph_cfg=graph_cfg,
            model_cfg=model_cfg,
            out_gpkg_path=out_gpkg_path,
        )

    def run(self) -> "ParkingProject":
        """
        Build graph, compute OD matrix and run the iterative allocation.

        Returns self so you can chain calls.
        """
        logger.info("Running ParkingProject: building graph, OD matrix and allocation.")
        self.model.build_graph()
        self.model.compute_od_matrix()
        self.model.run_allocation()
        logger.info("ParkingProject run completed.")
        return self

    def save_results(
        self,
        out_gpkg_path: Optional[str] = None,
        *,
        origins_layer_name: str = "origins_result",
        parks_layer_name: str = "parks_result",
    ) -> None:
        """
        Export results to a GeoPackage.

        If `out_gpkg_path` is not provided, the value passed at construction
        time (or via `from_files`) is used.
        """
        path = out_gpkg_path or self.out_gpkg_path
        if path is None:
            raise ValueError(
                "Output GeoPackage path is not set. "
                "Pass `out_gpkg_path` either to the constructor, `from_files`, "
                "or to this method."
            )
        logger.info("Saving results to GeoPackage: %s", path)
        self.model.export_results(
            out_gpkg_path=path,
            origins_layer_name=origins_layer_name,
            parks_layer_name=parks_layer_name,
        )

    def save_logs(self, out_csv_path: Optional[str] = None) -> None:
        """
        Save the iteration logs to CSV.

        If `out_csv_path` is omitted and the project has an `out_gpkg_path`,
        the logs file name is derived automatically.
        """
        if out_csv_path is None:
            if self.out_gpkg_path is None:
                raise ValueError(
                    "Cannot derive CSV path: neither `out_csv_path` nor "
                    "`out_gpkg_path` is set."
                )
            if self.out_gpkg_path.lower().endswith(".gpkg"):
                out_csv_path = self.out_gpkg_path[:-5] + "_iter_logs.csv"
            else:
                out_csv_path = self.out_gpkg_path + "_iter_logs.csv"

        logger.info("Saving iteration logs to CSV: %s", out_csv_path)
        self.model.export_logs(out_csv_path)

    def visualize(
        self,
        output_dir: Optional[str] = None,
        roads_path: Optional[str] = None,
        origins_layer: str = "origins_result",
        parks_layer: str = "parks_result",
        figsize: tuple[float, float] = (12, 10),
    ) -> dict:
        """
        Создает все визуализации результатов и сохраняет их в папку.

        Parameters
        ----------
        output_dir : str, optional
            Папка для сохранения визуализаций. Если None, используется output_data/visualizations
        roads_path : str, optional
            Путь к файлу с дорогами (для фона на картах)
        origins_layer : str, default="origins_result"
            Название слоя с кварталами в GeoPackage
        parks_layer : str, default="parks_result"
            Название слоя с парковками в GeoPackage
        figsize : tuple, default=(12, 10)
            Размер фигур

        Returns
        -------
        dict
            Словарь с названиями визуализаций и объектами фигур matplotlib
        """
        if self.model.origin_out_ is None or self.model.park_out_ is None:
            raise RuntimeError("Run run() before visualize(). Results are not available.")
        
        if self.out_gpkg_path is None:
            raise ValueError(
                "Cannot visualize: output GeoPackage path is not set. "
                "Run save_results() first or set out_gpkg_path."
            )
        
        if output_dir is None:
            # Определяем output_dir относительно out_gpkg_path
            gpkg_path = Path(self.out_gpkg_path)
            output_dir = str(gpkg_path.parent / "visualizations")
        
        logger.info("Creating visualizations in: %s", output_dir)
        
        return create_all_visualizations(
            results_gpkg_path=self.out_gpkg_path,
            output_dir=output_dir,
            roads_path=roads_path,
            origins_layer=origins_layer,
            parks_layer=parks_layer,
            figsize=figsize,
        )


def run_from_files(
    roads_path: str,
    origins_path: str,
    parks_path: str,
    out_gpkg_path: str,
    roads_layer: Optional[str] = None,
    origins_layer: Optional[str] = None,
    parks_layer: Optional[str] = None,
    origin_id_col: str = "origin_id",
    origin_demand_col: str = "D",
    park_id_col: str = "destination_id",
    park_capacity_col: str = "C",
) -> None:
    """
    Helper to run the model from files (GeoPackage/Shapefile/GeoJSON).

    NOTE: If using GeoPackage, pass layer names.
    """
    logger.info("Starting run_from_files helper.")
    project = ParkingProject.from_files(
        roads_path=roads_path,
        origins_path=origins_path,
        parks_path=parks_path,
        roads_layer=roads_layer,
        origins_layer=origins_layer,
        parks_layer=parks_layer,
        origin_id_col=origin_id_col,
        origin_demand_col=origin_demand_col,
        park_id_col=park_id_col,
        park_capacity_col=park_capacity_col,
        graph_cfg=GraphBuildConfig(
            walking_speed_kmh=4.8, time_field=None, speed_field_kmh=None
        ),
        model_cfg=ModelConfig(
            cutoff_min=10.0, max_iter=300, tol=1e-9, log_every=1, verbose=True
        ),
        out_gpkg_path=out_gpkg_path,
    )

    project.run()
    project.save_results()
    project.save_logs()
    logger.info("run_from_files finished. Results saved to: %s", out_gpkg_path)


__all__ = ["ParkingProject", "run_from_files"]



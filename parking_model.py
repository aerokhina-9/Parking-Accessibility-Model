"""
parking_model.py

Iterative parking allocation model with competition + OD matrix creation from a road graph.

This module now serves as a *facade* over the internal OOP modules:

- `parking_model_pkg.probability` – функция вероятности ходьбы `p_walk_piecewise`
- `parking_model_pkg.parking_config` – конфигурации `GraphBuildConfig`, `ModelConfig`
- `parking_model_pkg.parking_core` – ядро модели `ParkingAccessibilityModel`
- `parking_model_pkg.parking_project` – высокоуровневый класс `ParkingProject` и функция `run_from_files`
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

from parking_model_pkg import (
    GraphBuildConfig,
    ModelConfig,
    ParkingAccessibilityModel,
    ParkingProject,
    create_all_visualizations,
    p_walk_exponential,
    p_walk_piecewise,
    plot_coverage_distribution,
    plot_od_flows,
    plot_origin_coverage_map,
    plot_parking_load_distribution,
    plot_parking_load_map,
    run_from_files,
)

__all__ = [
    "p_walk_piecewise",
    "p_walk_exponential",
    "GraphBuildConfig",
    "ModelConfig",
    "ParkingAccessibilityModel",
    "ParkingProject",
    "run_from_files",
    "plot_parking_load_map",
    "plot_origin_coverage_map",
    "plot_parking_load_distribution",
    "plot_coverage_distribution",
    "plot_od_flows",
    "create_all_visualizations",
]


def load_config(config_path: str = "config.json"):
    """
    Загружает конфигурацию из JSON файла.
    
    Parameters
    ----------
    config_path : str, default="config.json"
        Путь к файлу конфигурации
        
    Returns
    -------
    dict
        Словарь с конфигурацией
    """
    import json
    from pathlib import Path
    
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    return config


def create_probability_function(prob_config: dict):
    """
    Создает функцию вероятности на основе конфигурации.
    
    Parameters
    ----------
    prob_config : dict
        Конфигурация функции вероятности из JSON:
        {
            "type": "builtin" | "custom",
            "name": "p_walk_exponential" | "p_walk_piecewise" | путь к модулю,
            "parameters": {...}  # параметры для встроенных функций
        }
        
    Returns
    -------
    Callable
        Функция вероятности
    """
    from importlib import import_module
    
    prob_type = prob_config.get("type", "builtin")
    prob_name = prob_config.get("name", "p_walk_exponential")
    prob_params = prob_config.get("parameters", {})
    
    if prob_type == "builtin":
        # Встроенные функции
        if prob_name == "p_walk_exponential":
            def p_func(times):
                return p_walk_exponential(
                    times,
                    t0=prob_params.get("t0", 5.0),
                    t1=prob_params.get("t1", 10.0),
                    p_at_t1=prob_params.get("p_at_t1", 0.2),
                )
            return p_func
        elif prob_name == "p_walk_piecewise":
            def p_func(times):
                return p_walk_piecewise(
                    times,
                    t0=prob_params.get("t0", 5.0),
                    t1=prob_params.get("t1", 10.0),
                    p_at_t1=prob_params.get("p_at_t1", 0.2),
                )
            return p_func
        else:
            raise ValueError(f"Unknown builtin probability function: {prob_name}")
    
    elif prob_type == "custom":
        # Пользовательская функция из модуля
        if "." in prob_name:
            # Путь к модулю и функции: "my_module.my_function"
            module_path, func_name = prob_name.rsplit(".", 1)
            module = import_module(module_path)
            return getattr(module, func_name)
        else:
            raise ValueError(
                "For custom functions, provide full module path: 'my_module.my_function'"
            )
    
    else:
        raise ValueError(f"Unknown probability function type: {prob_type}")


if __name__ == "__main__":
    import os
    import json
    from pathlib import Path
    
    # Basic logging setup for script run. Libraries can override this if needed.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    
    # Загружаем конфигурацию из JSON
    project_root = Path(__file__).parent
    config_path = project_root / "config.json"
    
    logger.info("Loading configuration from: %s", config_path)
    config = load_config(str(config_path))
    
    # Извлекаем пути
    paths = config["paths"]
    input_dir = project_root / paths["input_dir"]
    output_dir = project_root / paths["output_dir"]
    
    # Создаем директории если их нет
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    
    # Формируем пути к файлам
    roads_path = input_dir / paths["roads_file"]
    origins_path = input_dir / paths["origins_file"]
    parks_path = input_dir / paths["parks_file"]
    out_gpkg_path = output_dir / paths["output_file"]
    
    # Создаем функцию вероятности из конфигурации
    prob_config = config["model_config"]["probability_function"]
    p_func = create_probability_function(prob_config)
    logger.info("Using probability function: %s (type: %s)", prob_config["name"], prob_config["type"])
    
    # Создаем конфигурации
    graph_cfg = GraphBuildConfig(
        walking_speed_kmh=config["graph_config"]["walking_speed_kmh"],
        time_field=config["graph_config"].get("time_field"),
        speed_field_kmh=config["graph_config"].get("speed_field_kmh"),
        bidirectional=config["graph_config"].get("bidirectional", True),
    )
    
    model_cfg = ModelConfig(
        cutoff_min=config["model_config"]["cutoff_min"],
        tol=config["model_config"]["tol"],
        max_iter=config["model_config"]["max_iter"],
        log_every=config["model_config"]["log_every"],
        verbose=config["model_config"]["verbose"],
        p_func=p_func,
    )
    
    # Запускаем модель
    logger.info("Initializing ParkingProject...")
    project = ParkingProject.from_files(
        roads_path=str(roads_path),
        origins_path=str(origins_path),
        parks_path=str(parks_path),
        roads_layer=config["layers"]["roads_layer"],
        origins_layer=config["layers"]["origins_layer"],
        parks_layer=config["layers"]["parks_layer"],
        origin_id_col=config["columns"]["origin_id_col"],
        origin_demand_col=config["columns"]["origin_demand_col"],
        park_id_col=config["columns"]["park_id_col"],
        park_capacity_col=config["columns"]["park_capacity_col"],
        graph_cfg=graph_cfg,
        model_cfg=model_cfg,
        out_gpkg_path=str(out_gpkg_path),
    )
    
    # Запускаем расчеты
    project.run()
    
    # Сохраняем результаты
    project.save_results(
        origins_layer_name=config["layers"]["origins_result_layer"],
        parks_layer_name=config["layers"]["parks_result_layer"],
    )
    project.save_logs()
    
    # Создаем визуализации если включено
    if config["visualization"].get("enabled", True):
        logger.info("Creating visualizations...")
        viz_output_dir = output_dir / config["visualization"].get("output_dir", "visualizations")
        roads_path_for_viz = str(roads_path) if config["visualization"].get("show_roads", True) else None
        figsize = tuple(config["visualization"].get("figsize", [12, 10]))
        
        project.visualize(
            output_dir=str(viz_output_dir),
            roads_path=roads_path_for_viz,
            figsize=figsize,
        )
    
    logger.info("All done! Results saved to: %s", output_dir)

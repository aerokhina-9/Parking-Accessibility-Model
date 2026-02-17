"""
Модуль для визуализации результатов модели распределения парковок.

Предоставляет функции для создания карт и графиков:
- Визуализация загрузки парковок на карте
- Визуализация покрытия кварталов на карте
- Графики распределения загрузки
- Графики покрытия
- Визуализация потоков (OD pairs) на карте
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)


def plot_parking_load_map(
    parks_gdf: gpd.GeoDataFrame,
    load_column: str = "park_load",
    output_path: Optional[str] = None,
    figsize: tuple[float, float] = (12, 10),
    cmap: str = "RdYlGn_r",
    title: str = "Загрузка парковок",
    show_roads: Optional[gpd.GeoDataFrame] = None,
) -> plt.Figure:
    """
    Создает карту загрузки парковок.

    Parameters
    ----------
    parks_gdf : gpd.GeoDataFrame
        GeoDataFrame с парковками и колонкой загрузки
    load_column : str, default="park_load"
        Название колонки с загрузкой (0-1 или 0-100)
    output_path : str, optional
        Путь для сохранения карты. Если None, карта не сохраняется
    figsize : tuple, default=(12, 10)
        Размер фигуры
    cmap : str, default="RdYlGn_r"
        Цветовая схема matplotlib
    title : str, default="Загрузка парковок"
        Заголовок карты
    show_roads : gpd.GeoDataFrame, optional
        Если задан, отображает дороги на фоне

    Returns
    -------
    plt.Figure
        Объект фигуры matplotlib
    """
    logger.info("Creating parking load map.")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Нормализуем загрузку к 0-1 если нужно
    load = parks_gdf[load_column].copy()
    if load.max() > 1.0:
        load = load / 100.0
    
    # Вычисляем bbox от точек парковок
    bounds = parks_gdf.total_bounds
    margin = 0.01  # 1% отступ
    x_margin = (bounds[2] - bounds[0]) * margin
    y_margin = (bounds[3] - bounds[1]) * margin
    
    # Отображаем дороги если заданы (но bbox будет от точек)
    if show_roads is not None:
        show_roads.plot(ax=ax, color="lightgray", linewidth=0.5, alpha=0.5, zorder=1)
    
    # Отображаем парковки
    parks_gdf.plot(
        ax=ax,
        column=load_column,
        cmap=cmap,
        markersize=50,
        edgecolor="black",
        linewidth=0.5,
        legend=True,
        legend_kwds={"label": "Загрузка", "shrink": 0.8},
        vmin=0,
        vmax=1,
        zorder=2,
    )
    
    # Устанавливаем границы от точек парковок
    ax.set_xlim(bounds[0] - x_margin, bounds[2] + x_margin)
    ax.set_ylim(bounds[1] - y_margin, bounds[3] + y_margin)
    
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Долгота", fontsize=12)
    ax.set_ylabel("Широта", fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Parking load map saved to: %s", output_path)
    
    return fig


def plot_origin_coverage_map(
    origins_gdf: gpd.GeoDataFrame,
    coverage_column: str = "coverage",
    output_path: Optional[str] = None,
    figsize: tuple[float, float] = (12, 10),
    cmap: str = "RdYlGn",
    title: str = "Покрытие кварталов",
    show_roads: Optional[gpd.GeoDataFrame] = None,
) -> plt.Figure:
    """
    Создает карту покрытия кварталов (origins).

    Parameters
    ----------
    origins_gdf : gpd.GeoDataFrame
        GeoDataFrame с кварталами и колонкой покрытия
    coverage_column : str, default="coverage"
        Название колонки с покрытием (0-1)
    output_path : str, optional
        Путь для сохранения карты
    figsize : tuple, default=(12, 10)
        Размер фигуры
    cmap : str, default="RdYlGn"
        Цветовая схема matplotlib
    title : str, default="Покрытие кварталов"
        Заголовок карты
    show_roads : gpd.GeoDataFrame, optional
        Если задан, отображает дороги на фоне

    Returns
    -------
    plt.Figure
        Объект фигуры matplotlib
    """
    logger.info("Creating origin coverage map.")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Вычисляем bbox от точек кварталов
    bounds = origins_gdf.total_bounds
    margin = 0.01  # 1% отступ
    x_margin = (bounds[2] - bounds[0]) * margin
    y_margin = (bounds[3] - bounds[1]) * margin
    
    # Отображаем дороги если заданы (но bbox будет от точек)
    if show_roads is not None:
        show_roads.plot(ax=ax, color="lightgray", linewidth=0.5, alpha=0.5, zorder=1)
    
    # Отображаем кварталы
    origins_gdf.plot(
        ax=ax,
        column=coverage_column,
        cmap=cmap,
        edgecolor="black",
        linewidth=0.5,
        legend=True,
        legend_kwds={"label": "Покрытие", "shrink": 0.8},
        vmin=0,
        vmax=1,
        zorder=2,
    )
    
    # Устанавливаем границы от точек кварталов
    ax.set_xlim(bounds[0] - x_margin, bounds[2] + x_margin)
    ax.set_ylim(bounds[1] - y_margin, bounds[3] + y_margin)
    
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Долгота", fontsize=12)
    ax.set_ylabel("Широта", fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Origin coverage map saved to: %s", output_path)
    
    return fig


def plot_parking_load_distribution(
    parks_gdf: gpd.GeoDataFrame,
    load_column: str = "park_load",
    output_path: Optional[str] = None,
    figsize: tuple[float, float] = (10, 6),
    bins: int = 30,
    title: str = "Распределение загрузки парковок",
) -> plt.Figure:
    """
    Создает гистограмму распределения загрузки парковок.

    Parameters
    ----------
    parks_gdf : gpd.GeoDataFrame
        GeoDataFrame с парковками
    load_column : str, default="park_load"
        Название колонки с загрузкой
    output_path : str, optional
        Путь для сохранения графика
    figsize : tuple, default=(10, 6)
        Размер фигуры
    bins : int, default=30
        Количество бинов для гистограммы
    title : str, default="Распределение загрузки парковок"
        Заголовок графика

    Returns
    -------
    plt.Figure
        Объект фигуры matplotlib
    """
    logger.info("Creating parking load distribution plot.")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    load = parks_gdf[load_column].dropna()
    
    if len(load) == 0:
        ax.text(0.5, 0.5, "Нет данных для отображения", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=14, fontweight="bold")
        plt.tight_layout()
        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            logger.info("Parking load distribution plot saved to: %s", output_path)
        return fig
    
    if load.max() > 1.0:
        load = load / 100.0
    
    # Адаптивно выбираем количество бинов
    unique_values = load.nunique()
    data_range = load.max() - load.min()
    
    # Если все значения одинаковые или диапазон очень мал, используем меньше бинов
    if unique_values <= 1 or data_range < 1e-10:
        actual_bins = min(bins, max(1, unique_values))
        if actual_bins == 1:
            # Если все значения одинаковые, показываем как одну точку
            ax.axvline(load.iloc[0], color="steelblue", linewidth=3, label=f"Все значения: {load.iloc[0]:.2f}")
            ax.set_xlim(load.iloc[0] - 0.1, load.iloc[0] + 0.1)
        else:
            actual_bins = 5  # Минимум для визуализации
    else:
        # Ограничиваем количество бинов в зависимости от диапазона данных
        actual_bins = min(bins, max(5, int(data_range * 100) + 1))
    
    ax.hist(load, bins=actual_bins, edgecolor="black", alpha=0.7, color="steelblue")
    ax.axvline(load.mean(), color="red", linestyle="--", linewidth=2, label=f"Среднее: {load.mean():.2f}")
    ax.axvline(load.median(), color="green", linestyle="--", linewidth=2, label=f"Медиана: {load.median():.2f}")
    
    ax.set_xlabel("Загрузка", fontsize=12)
    ax.set_ylabel("Количество парковок", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Parking load distribution plot saved to: %s", output_path)
    
    return fig


def plot_coverage_distribution(
    origins_gdf: gpd.GeoDataFrame,
    coverage_column: str = "coverage",
    output_path: Optional[str] = None,
    figsize: tuple[float, float] = (10, 6),
    bins: int = 30,
    title: str = "Распределение покрытия кварталов",
) -> plt.Figure:
    """
    Создает гистограмму распределения покрытия кварталов.

    Parameters
    ----------
    origins_gdf : gpd.GeoDataFrame
        GeoDataFrame с кварталами
    coverage_column : str, default="coverage"
        Название колонки с покрытием
    output_path : str, optional
        Путь для сохранения графика
    figsize : tuple, default=(10, 6)
        Размер фигуры
    bins : int, default=30
        Количество бинов для гистограммы
    title : str, default="Распределение покрытия кварталов"
        Заголовок графика

    Returns
    -------
    plt.Figure
        Объект фигуры matplotlib
    """
    logger.info("Creating coverage distribution plot.")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    coverage = origins_gdf[coverage_column].dropna()
    
    if len(coverage) == 0:
        ax.text(0.5, 0.5, "Нет данных для отображения", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=14, fontweight="bold")
        plt.tight_layout()
        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
            logger.info("Coverage distribution plot saved to: %s", output_path)
        return fig
    
    # Адаптивно выбираем количество бинов
    unique_values = coverage.nunique()
    data_range = coverage.max() - coverage.min()
    
    # Если все значения одинаковые или диапазон очень мал, используем меньше бинов
    if unique_values <= 1 or data_range < 1e-10:
        actual_bins = min(bins, max(1, unique_values))
        if actual_bins == 1:
            # Если все значения одинаковые, показываем как одну точку
            ax.axvline(coverage.iloc[0], color="coral", linewidth=3, label=f"Все значения: {coverage.iloc[0]:.2f}")
            ax.set_xlim(coverage.iloc[0] - 0.1, coverage.iloc[0] + 0.1)
        else:
            actual_bins = 5  # Минимум для визуализации
    else:
        # Ограничиваем количество бинов в зависимости от диапазона данных
        actual_bins = min(bins, max(5, int(data_range * 100) + 1))
    
    ax.hist(coverage, bins=actual_bins, edgecolor="black", alpha=0.7, color="coral")
    ax.axvline(coverage.mean(), color="red", linestyle="--", linewidth=2, label=f"Среднее: {coverage.mean():.2f}")
    ax.axvline(coverage.median(), color="green", linestyle="--", linewidth=2, label=f"Медиана: {coverage.median():.2f}")
    
    ax.set_xlabel("Покрытие", fontsize=12)
    ax.set_ylabel("Количество кварталов", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("Coverage distribution plot saved to: %s", output_path)
    
    return fig


def plot_od_flows(
    origins_gdf: gpd.GeoDataFrame,
    parks_gdf: gpd.GeoDataFrame,
    od_df: pd.DataFrame,
    origin_id_col: str = "origin_id",
    park_id_col: str = "destination_id",
    flow_column: str = "allocated_x",
    output_path: Optional[str] = None,
    figsize: tuple[float, float] = (14, 12),
    min_flow: float = 0.1,
    title: str = "Потоки распределения (OD pairs)",
    show_roads: Optional[gpd.GeoDataFrame] = None,
) -> plt.Figure:
    """
    Создает карту потоков от кварталов к парковкам.

    Parameters
    ----------
    origins_gdf : gpd.GeoDataFrame
        GeoDataFrame с кварталами
    parks_gdf : gpd.GeoDataFrame
        GeoDataFrame с парковками
    od_df : pd.DataFrame
        DataFrame с OD парами и потоками
    origin_id_col : str, default="origin_id"
        Название колонки с ID квартала
    park_id_col : str, default="destination_id"
        Название колонки с ID парковки
    flow_column : str, default="allocated_x"
        Название колонки с потоком
    output_path : str, optional
        Путь для сохранения карты
    figsize : tuple, default=(14, 12)
        Размер фигуры
    min_flow : float, default=0.1
        Минимальный поток для отображения (фильтрация)
    title : str, default="Потоки распределения (OD pairs)"
        Заголовок карты
    show_roads : gpd.GeoDataFrame, optional
        Если задан, отображает дороги на фоне

    Returns
    -------
    plt.Figure
        Объект фигуры matplotlib
    """
    logger.info("Creating OD flows map.")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Фильтруем потоки по минимальному значению
    flows = od_df[od_df[flow_column] >= min_flow].copy()
    
    if len(flows) == 0:
        logger.warning("No flows above min_flow threshold. Try reducing min_flow.")
        ax.text(0.5, 0.5, "Нет потоков для отображения", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=16, fontweight="bold")
        plt.tight_layout()
        if output_path:
            fig.savefig(output_path, dpi=300, bbox_inches="tight")
        return fig
    
    # Получаем центроиды для origins и parks
    origins_centroids = origins_gdf.copy()
    origins_centroids["geometry"] = origins_centroids.geometry.centroid
    
    parks_centroids = parks_gdf.copy()
    parks_centroids["geometry"] = parks_centroids.geometry.centroid
    
    # Вычисляем bbox от всех точек (origins + parks)
    all_points = gpd.GeoDataFrame(
        geometry=list(origins_centroids.geometry) + list(parks_centroids.geometry),
        crs=origins_gdf.crs
    )
    bounds = all_points.total_bounds
    margin = 0.01  # 1% отступ
    x_margin = (bounds[2] - bounds[0]) * margin
    y_margin = (bounds[3] - bounds[1]) * margin
    
    # Отображаем дороги если заданы (но bbox будет от точек)
    if show_roads is not None:
        show_roads.plot(ax=ax, color="lightgray", linewidth=0.3, alpha=0.5, zorder=1)
    
    # Создаем словари для быстрого доступа
    origin_geom = dict(zip(origins_centroids[origin_id_col], origins_centroids.geometry))
    park_geom = dict(zip(parks_centroids[park_id_col], parks_centroids.geometry))
    
    # Нормализуем потоки для ширины линий
    max_flow = flows[flow_column].max()
    flows["linewidth"] = (flows[flow_column] / max_flow) * 3 + 0.5  # от 0.5 до 3.5
    
    # Рисуем линии потоков
    for _, row in flows.iterrows():
        oid = row[origin_id_col]
        pid = row[park_id_col]
        
        if oid in origin_geom and pid in park_geom:
            origin_pt = origin_geom[oid]
            park_pt = park_geom[pid]
            
            ax.plot(
                [origin_pt.x, park_pt.x],
                [origin_pt.y, park_pt.y],
                color="blue",
                alpha=0.3,
                linewidth=row["linewidth"],
                zorder=2,
            )
    
    # Отображаем origins
    origins_centroids.plot(ax=ax, color="green", markersize=20, label="Кварталы", zorder=3, edgecolor="black", linewidth=0.5)
    
    # Отображаем parks
    parks_centroids.plot(ax=ax, color="red", markersize=30, label="Парковки", zorder=4, edgecolor="black", linewidth=0.5)
    
    # Устанавливаем границы от точек (origins + parks)
    ax.set_xlim(bounds[0] - x_margin, bounds[2] + x_margin)
    ax.set_ylim(bounds[1] - y_margin, bounds[3] + y_margin)
    
    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Долгота", fontsize=12)
    ax.set_ylabel("Широта", fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info("OD flows map saved to: %s", output_path)
    
    return fig


def create_all_visualizations(
    results_gpkg_path: str,
    output_dir: str,
    roads_path: Optional[str] = None,
    origins_layer: str = "origins_result",
    parks_layer: str = "parks_result",
    figsize: tuple[float, float] = (12, 10),
) -> dict[str, plt.Figure]:
    """
    Создает все визуализации результатов и сохраняет их в папку.

    Parameters
    ----------
    results_gpkg_path : str
        Путь к GeoPackage с результатами
    output_dir : str
        Папка для сохранения визуализаций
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
    dict[str, plt.Figure]
        Словарь с названиями визуализаций и объектами фигур
    """
    logger.info("Creating all visualizations from results: %s", results_gpkg_path)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Загружаем результаты
    origins = gpd.read_file(results_gpkg_path, layer=origins_layer)
    parks = gpd.read_file(results_gpkg_path, layer=parks_layer)
    
    # Загружаем дороги если заданы
    roads = None
    if roads_path:
        roads = gpd.read_file(roads_path)
        if roads.crs != origins.crs:
            roads = roads.to_crs(origins.crs)
    
    figures = {}
    
    # 1. Карта загрузки парковок
    fig1 = plot_parking_load_map(
        parks,
        output_path=str(output_path / "parking_load_map.png"),
        show_roads=roads,
        figsize=figsize,
    )
    figures["parking_load_map"] = fig1
    plt.close(fig1)
    
    # 2. Карта покрытия кварталов
    fig2 = plot_origin_coverage_map(
        origins,
        output_path=str(output_path / "origin_coverage_map.png"),
        show_roads=roads,
        figsize=figsize,
    )
    figures["origin_coverage_map"] = fig2
    plt.close(fig2)
    
    # 3. Распределение загрузки парковок
    fig3 = plot_parking_load_distribution(
        parks,
        output_path=str(output_path / "parking_load_distribution.png"),
        figsize=(10, 6),
    )
    figures["parking_load_distribution"] = fig3
    plt.close(fig3)
    
    # 4. Распределение покрытия кварталов
    fig4 = plot_coverage_distribution(
        origins,
        output_path=str(output_path / "coverage_distribution.png"),
        figsize=(10, 6),
    )
    figures["coverage_distribution"] = fig4
    plt.close(fig4)
    
    logger.info("All visualizations created and saved to: %s", output_dir)
    
    return figures


__all__ = [
    "plot_parking_load_map",
    "plot_origin_coverage_map",
    "plot_parking_load_distribution",
    "plot_coverage_distribution",
    "plot_od_flows",
    "create_all_visualizations",
]


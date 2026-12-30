"""
Tests for gigaseal webViz functionality

Note: These tests focus on non-visual aspects like config loading, data validation,
and HTML structure. Visual plot rendering requires manual validation.
"""
from gigaseal.webViz.tsDatabaseViewer import tsDatabaseViewer
from gigaseal.webViz.ephysDatabaseViewer import ephysDatabaseViewer
from gigaseal.webViz.webVizConfig import webVizConfig
from gigaseal.webViz.flaskApp import tsServer
import pandas as pd
from joblib import load
import os
import tempfile
import json
import yaml
from bs4 import BeautifulSoup
import pytest


def test_tsDatabase():
    """Test the tsDatabase class instantiation"""
    data_file = load(f'{os.path.dirname(__file__)}/test_data/known_good_df.joblib')
    db = tsDatabaseViewer(data_file, file_index='filename', folder_path='foldername')
    assert isinstance(db.database, pd.DataFrame)


def test_ephysDatabase():
    """Test the ephysDatabase class instantiation"""
    data_file = load(f'{os.path.dirname(__file__)}/test_data/known_good_df.joblib')
    db = ephysDatabaseViewer(data_file, file_index='filename', folder_path='foldername')
    assert isinstance(db.database, pd.DataFrame)


def test_config_defaults():
    """Test webVizConfig default values"""
    config = webVizConfig()
    assert config.file_index == 'filename.1'
    assert config.output_path == './'
    assert config.ext == '.abf'
    assert isinstance(config.table_vars, list)
    assert isinstance(config.color_schemes, list)


def test_config_json_load():
    """Test loading configuration from JSON file"""
    # Create temporary JSON config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        test_config = {
            'file_index': 'test_file',
            'output_path': '/test/output',
            'table_vars': ['var1', 'var2']
        }
        json.dump(test_config, f)
        temp_path = f.name
    
    try:
        config = webVizConfig(file=temp_path)
        assert config.file_index == 'test_file'
        assert config.output_path == '/test/output'
        assert config.table_vars == ['var1', 'var2']
    finally:
        os.unlink(temp_path)


def test_config_yaml_load():
    """Test loading configuration from YAML file"""
    # Create temporary YAML config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        test_config = {
            'file_index': 'test_file_yaml',
            'output_path': '/test/output/yaml',
            'para_vars': ['p1', 'p2', 'p3']
        }
        yaml.safe_dump(test_config, f)
        temp_path = f.name
    
    try:
        config = webVizConfig(file=temp_path)
        assert config.file_index == 'test_file_yaml'
        assert config.output_path == '/test/output/yaml'
        assert config.para_vars == ['p1', 'p2', 'p3']
    finally:
        os.unlink(temp_path)


def test_config_save_json():
    """Test saving configuration to JSON"""
    config = webVizConfig(file_index='saved_test', table_vars=['a', 'b', 'c'])
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_path = f.name
    
    try:
        config.save_to_json(temp_path)
        # Load back and verify
        with open(temp_path, 'r', encoding='utf-8') as f:
            loaded = json.load(f)
        assert loaded['file_index'] == 'saved_test'
        assert loaded['table_vars'] == ['a', 'b', 'c']
    finally:
        os.unlink(temp_path)


def test_config_save_yaml():
    """Test saving configuration to YAML"""
    config = webVizConfig(file_index='saved_yaml', para_vars=['x', 'y', 'z'])
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        temp_path = f.name
    
    try:
        config.save_to_yaml(temp_path)
        # Load back and verify
        with open(temp_path, 'r', encoding='utf-8') as f:
            loaded = yaml.safe_load(f)
        assert loaded['file_index'] == 'saved_yaml'
        assert loaded['para_vars'] == ['x', 'y', 'z']
    finally:
        os.unlink(temp_path)


def test_config_programmatic():
    """Test setting config values programmatically"""
    config = webVizConfig(
        file_index='programmatic_test',
        output_path='/custom/path',
        table_vars=['v1', 'v2'],
        custom_option='custom_value'
    )
    assert config.file_index == 'programmatic_test'
    assert config.output_path == '/custom/path'
    assert config.custom_option == 'custom_value'


def test_flask_server_initialization():
    """Test Flask server can be instantiated"""
    config = webVizConfig()
    server = tsServer(config=config, static=False)
    assert server.app is not None
    assert hasattr(server, 'setup_routes')


def test_flask_path_validation():
    """Test path validation prevents directory traversal"""
    config = webVizConfig()
    server = tsServer(config=config, static=False)
    
    # Test invalid paths
    assert server._validate_path('../../../etc', 'passwd') is None
    assert server._validate_path('', '') is None
    assert server._validate_path(None, 'test') is None


def test_csv_data_validation():
    """Test that database viewer can handle different CSV formats"""
    # Create test CSV
    test_df = pd.DataFrame({
        'filename': ['file1', 'file2', 'file3'],
        'foldername': ['/path1', '/path2', '/path3'],
        'value1': [1.0, 2.0, 3.0],
        'value2': [10, 20, 30]
    })
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
        test_df.to_csv(f, index=False)
        temp_path = f.name
    
    try:
        # Test that viewer can load the CSV
        db = ephysDatabaseViewer(temp_path, file_index='filename', folder_path='foldername')
        assert isinstance(db.database, pd.DataFrame)
        assert len(db.database) == 3
    finally:
        os.unlink(temp_path)


def _build_static(tmp_path, monkeypatch, **style):
    """Build a small static page without starting its server; returns (output dir, page settings)."""
    from gigaseal.webViz import ephysDatabaseViewer as viewer

    class NoServer:
        def __init__(self, *args, **kwargs):
            raise SystemExit

    monkeypatch.setattr(viewer, "HTTPServer", NoServer)
    monkeypatch.chdir(tmp_path)  # the build changes directory before serving; this restores it
    csv = tmp_path / "db.csv"
    n = 12  # the builder clusters the rows, so it needs more than a few
    pd.DataFrame({'name': [f'cell{k}' for k in range(n)], 'kind': ['x', 'y'] * (n // 2),
                  'v1': [k * 1.5 for k in range(n)], 'v2': [(k * 7) % n for k in range(n)],
                  'Umap X': [float(k) for k in range(n)], 'Umap Y': [float(n - k) for k in range(n)]}).to_csv(csv, index=False)
    out = tmp_path / "site"
    config = webVizConfig(file_index='name', file_path='name', table_vars_rq=['name'], table_vars=['v1'],
                          para_vars=['v1', 'v2'], para_var_colors='v1', umap_labels=['kind'], table_spec={},
                          hidden_table=True, table_style='cards', plots_path='.', output_path=str(out), **style)
    with pytest.raises(SystemExit):
        viewer.main(str(csv), config=config, static=True)
    first_line = (out / "assets" / "data.js").read_text(encoding="utf-8").splitlines()[0]
    return out, json.loads(first_line.removeprefix("var webviz_cfg = "))


def test_page_style_settings(tmp_path, monkeypatch):
    """custom_css is exported and linked after every other stylesheet; umap_equal_axes reaches the page."""
    css = tmp_path / "mine.css"
    css.write_text("body { background-color: #e1e0d4; }")
    out, cfg = _build_static(tmp_path, monkeypatch, custom_css=str(css), umap_equal_axes=True)
    sheets = [x['href'] for x in BeautifulSoup((out / "index.html").read_text(encoding="utf-8"), 'html.parser').find_all('link', rel='stylesheet')]
    assert sheets[-1] == 'assets/css/custom.css'
    assert (out / "assets" / "css" / "custom.css").read_text(encoding="utf-8") == css.read_text(encoding="utf-8")
    assert cfg['umap_equal_axes'] is True
    assert 'webviz_cfg.umap_equal_axes' in (out / "assets" / "template.js").read_text(encoding="utf-8")


def test_page_style_defaults_off(tmp_path, monkeypatch):
    out, cfg = _build_static(tmp_path, monkeypatch)
    assert 'custom.css' not in (out / "index.html").read_text(encoding="utf-8")
    assert cfg['umap_equal_axes'] is False


def test_missing_custom_css(tmp_path):
    from gigaseal.webViz import ephysDatabaseViewer as viewer
    with pytest.raises(FileNotFoundError, match="nope.css"):
        viewer.main("unused.csv", config=webVizConfig(custom_css=str(tmp_path / "nope.css")), static=True)


# Note: Visual rendering tests (HTML plots, Plotly graphs) require manual validation
# The following aspects should be tested manually:
# - UMAP scatter plot rendering
# - Parallel coordinates plot rendering  
# - Bootstrap table display
# - Interactive filtering between plots
# - Trace loading in dynamic mode
# - F-I curve display


if __name__ == "__main__":
    print("Running webViz tests...")
    test_tsDatabase()
    print("✓ tsDatabase instantiation")
    test_ephysDatabase()
    print("✓ ephysDatabase instantiation")
    test_config_defaults()
    print("✓ Config defaults")
    test_config_json_load()
    print("✓ JSON config loading")
    test_config_yaml_load()
    print("✓ YAML config loading")
    test_config_save_json()
    print("✓ JSON config saving")
    test_config_save_yaml()
    print("✓ YAML config saving")
    test_config_programmatic()
    print("✓ Programmatic config")
    test_flask_server_initialization()
    print("✓ Flask server initialization")
    test_flask_path_validation()
    print("✓ Path validation")
    test_csv_data_validation()
    print("✓ CSV data validation")
    print("\n✓ All webViz tests passed successfully!")
    print("\nNote: Visual plot rendering requires manual validation.")
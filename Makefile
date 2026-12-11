# These names are convenience targets, not files to create in the repository.
.PHONY: install schema

# Install the project's Python dependencies from their version ranges.
install:
	python -m pip install -r requirements.txt

# Create the four-table DuckDB schema; this target does not generate data rows.
schema:
	python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb'); c.execute(open('src/sql/01_schema.sql').read()); print(c.execute('show tables').fetchall()); c.close()"

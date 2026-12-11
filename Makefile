.PHONY: install schema

install:
	python -m pip install -r requirements.txt

schema:
	python -c "import duckdb; c=duckdb.connect('data/warehouse/finpulse_broking.duckdb'); c.execute(open('src/sql/01_schema.sql').read()); print(c.execute('show tables').fetchall()); c.close()"

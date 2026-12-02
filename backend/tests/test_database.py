from app import database


def test_database_main_reads_environment_when_called(monkeypatch):
    settings = {
        "POSTGRES_USER": "smartlane-test-user",
        "POSTGRES_PASSWORD": "smartlane-test-password",
        "POSTGRES_DB": "smartlane-test-db",
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": "5432",
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)

    captured = {}
    connection = object()

    def connect(connection_string):
        captured["connection_string"] = connection_string
        return connection

    monkeypatch.setattr(database.psycopg2, "connect", connect)

    assert database.main() is connection
    assert "port=5432" in captured["connection_string"]
    assert "dbname='smartlane-test-db'" in captured["connection_string"]

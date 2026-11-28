package example;

public class Value {
    public String label() {
        return Boolean.getBoolean("reproflake.fixture.trigger") ? "wrong" : "stable";
    }
}

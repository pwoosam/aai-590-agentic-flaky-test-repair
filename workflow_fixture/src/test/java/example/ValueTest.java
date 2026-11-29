package example;

import org.junit.Test;
import static org.junit.Assert.assertEquals;

public class ValueTest {
    @Test
    public void verifiesLabel() {
        assertEquals("stable", new Value().label());
    }
}

import socket

import pytest


def test_connecting_to_the_ldt_broker_is_refused(no_outside_network):
    with pytest.raises(OSError, match="outside this machine"):
        socket.create_connection(("joe", 61613), timeout=1)
    assert no_outside_network == ["look up joe"]
    no_outside_network.clear()  # the refusal is the point: let the test pass


def test_connecting_to_an_address_outside_is_refused(no_outside_network):
    s = socket.socket()
    try:
        with pytest.raises(OSError, match="outside this machine"):
            s.connect(("10.10.130.138", 61613))  # the test broker's address
    finally:
        s.close()
    assert no_outside_network == ["connect 10.10.130.138:61613"]
    no_outside_network.clear()


def test_looking_up_a_name_outside_is_refused(no_outside_network):
    with pytest.raises(OSError, match="outside this machine"):
        socket.getaddrinfo("tanagra.lowell.local", 61613)
    no_outside_network.clear()


def test_this_machine_is_still_reachable(no_outside_network):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=2):
            pass
    assert no_outside_network == []

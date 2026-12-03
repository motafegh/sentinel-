// SPDX-License-Identifier: MIT
pragma solidity 0.8.22;

contract Control {
    uint256 public value;

    function setValue(uint256 input) external {
        value = input % 10;
    }

    function echidna_value_bounded() public view returns (bool) {
        return value < 10;
    }
}

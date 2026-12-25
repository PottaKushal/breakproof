// Test helper: reads one string per line (\n written as the two bytes 0x01 'n') and prints
// done, prefix or no.
#include <cstdio>
#include <iostream>

#include "constrain.h"

int main() {
    const std::vector<std::string> tools{"get_break", "get_rates", "resolve"};
    std::string line;
    while (std::getline(std::cin, line)) {
        for (auto& c : line)
            if (c == '\x01') c = '\n';
        ToolCallGrammar g(&tools);
        const bool ok = g.feed(line);
        std::puts(!ok ? "no" : g.done() ? "done" : "prefix");
    }
}

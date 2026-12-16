CC ?= gcc
CXX ?= g++
CFLAGS ?= -O3 -DNDEBUG
CXXFLAGS ?= -O3 -DNDEBUG -std=c++17

.PHONY: all clean
all: space_entropy

libsais.o: libsais/libsais.c libsais/libsais.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

space_entropy: space_entropy.cpp libsais/libsais.h libsais.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(LDFLAGS) space_entropy.cpp libsais.o $(LDLIBS) -o $@

clean:
	rm -f space_entropy libsais.o

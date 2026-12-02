SHELL := /usr/bin/env bash
MAKEFLAGS += -r
.SUFFIXES:
.SECONDARY:

SUBDIRS := sdp4bit/ zfp/

all:
	@set -e; for dir in $(SUBDIRS); do \
        echo "Creating directory $(SUBOBJDIR)/$$dir"; \
        mkdir -p $(SUBOBJDIR)/$$dir; \
		if [ -f $$dir/Makefile ]; then \
			$(MAKE) -C $$dir SUBOBJDIR=$(SUBOBJDIR); \
		fi; \
	done

.PHONY: all
